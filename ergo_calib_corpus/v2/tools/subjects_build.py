#!/usr/bin/env python3
"""Fetch reusable English text and build independently attributable subject pools."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import re
import shutil
import tempfile
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import requests
from pyarrow import parquet
from tokenizers import Tokenizer


TOOLS = Path(__file__).resolve().parent
CORPUS = TOOLS.parent
TOKENIZER = CORPUS.parents[1] / "models" / "Ergo-EXL3-3.25bpw-HawkBearPig" / "tokenizer.json"
HEADERS = {"User-Agent": "LocalInferenceLab/1.0 (internal English corpus; Python requests)"}
MIN_TOKENS = 350
MAX_TOKENS = 8192
LENGTHS = (850, 1200, 1500, 2000, 2900, 3800, 5300, 7950)
REFERENCE_HEADINGS = {
    "acknowledgements",
    "bibliography",
    "citations",
    "external links",
    "footnotes",
    "further reading",
    "general references",
    "literature",
    "notes",
    "references",
    "see also",
    "sources",
    "works cited",
}
GUTENBERG = [
    (11, "fantasy"),
    (35, "science-fiction"),
    (76, "american-novel"),
    (84, "gothic-novel"),
    (1260, "british-novel"),
    (1400, "british-novel"),
    (174, "gothic-novel"),
    (345, "epistolary-fiction"),
    (4217, "short-fiction"),
]
SNAPSHOT = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en"


@dataclass(frozen=True)
class Document:
    domain: str
    subdomain: str
    source: str
    license: str
    text: str


def get(url: str, params: dict | None = None) -> requests.Response:
    for attempt in range(4):
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=(8, 55))
            if response.status_code in (429, 500, 502, 503, 504):
                delay = response.headers.get("Retry-After", "")
                time.sleep(float(delay) if delay.isdigit() else 2**attempt)
                continue
            response.raise_for_status()
            return response
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError(f"Repeated transient failures from {url}")


def get_shard(cache: Path, index: int) -> Path:
    local = cache / f"{index:02}.parquet"
    if local.is_file():
        return local
    url = f"{SNAPSHOT}/train-{index:05}-of-00041.parquet"
    temporary = local.with_suffix(".part")
    with requests.get(url, headers=HEADERS, stream=True, timeout=(10, 90)) as response:
        response.raise_for_status()
        with temporary.open("wb") as handle:
            shutil.copyfileobj(response.raw, handle, length=1024 * 1024)
    temporary.replace(local)
    return local


def clean_wiki(text: str) -> str:
    paragraphs = []
    excluded_section_level = 0
    for line in text.splitlines():
        line = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", line).strip()
        if not line:
            continue
        heading = re.fullmatch(r"(={2,6})\s*(.+?)\s*\1", line)
        if heading:
            level = len(heading[1])
            if excluded_section_level and level > excluded_section_level:
                continue
            excluded_section_level = 0
            name = heading[2].strip()
            if name.casefold() in REFERENCE_HEADINGS:
                excluded_section_level = level
                continue
            line = name
        if not excluded_section_level and line.casefold() not in REFERENCE_HEADINGS:
            paragraphs.append(line)
    return "\n\n".join(paragraphs)


def get_gutenberg(book: int, group: str) -> list[Document]:
    source = f"https://www.gutenberg.org/ebooks/{book}"
    response = get(f"https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt")
    text = response.content.decode("utf-8-sig").replace("\r\n", "\n")
    start = re.search(r"^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG.*$", text, re.M)
    end = re.search(r"^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG.*$", text, re.M)
    if not start or not end or end.start() <= start.end():
        raise ValueError(f"Missing public text delimiters for {source}")
    stripped = text[start.end() : end.start()].strip()
    paragraphs = [re.sub(r"\s*\n\s*", " ", p) for p in re.split(r"\n\s*\n", stripped)]
    body = "\n\n".join(p.strip() for p in paragraphs if p.strip())
    return [Document("fiction", group, source, "Public-Domain-US", body)]


def gather(cache: Path, shard_count: int) -> tuple[dict[str, list[Document]], set[str]]:
    domains = set()
    titles = {}
    for line in (TOOLS / "subjects_sources.txt").read_text(encoding="utf-8-sig").splitlines():
        domain, group, listing = line.split("|", 2)
        domains.add(domain)
        for title in listing.split(";"):
            titles.setdefault(title, (domain, group))
    documents = defaultdict(list)
    cache.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        books = [pool.submit(get_gutenberg, book, group) for book, group in GUTENBERG]
        shards = list(pool.map(lambda index: get_shard(cache, index), range(shard_count)))
        for (book, _), future in zip(GUTENBERG, books):
            try:
                for doc in future.result():
                    documents[doc.domain].append(doc)
            except (requests.RequestException, ValueError) as error:
                print(f"Gutenberg title {book} skipped: {error}", flush=True)

    matched = {}
    for shard in shards:
        rows = parquet.read_table(
            shard, columns=["title", "url", "text"], filters=[("title", "in", list(titles))]
        ).to_pylist()
        for row in rows:
            matched[row["title"]] = (row["url"], row["text"])
    for title, (domain, group) in titles.items():
        if title in matched:
            source, body = matched[title]
            body = clean_wiki(body)
            if len(body) > 1200:
                documents[domain].append(Document(domain, group, source, "CC-BY-SA-4.0", body))
    print(f"Loaded {len(matched)} named Wikipedia articles from {shard_count} shards", flush=True)
    return documents, domains


def split_chunks(text: str, tokenizer: Tokenizer, rng: random.Random):
    encoding = tokenizer.encode(text, add_special_tokens=False)
    if len(encoding.ids) < MIN_TOKENS:
        return
    offsets = encoding.offsets
    paragraph_ends = {m.start() for m in re.finditer(r"\n\n", text)}
    offset = 0
    while len(offsets) - offset >= MIN_TOKENS:
        desired = rng.choice(LENGTHS)
        position = min(offset + desired, len(offsets))
        if len(offsets) - offset <= MAX_TOKENS and len(offsets) - position < MIN_TOKENS:
            position = len(offsets)
        else:
            earliest = offset + max(MIN_TOKENS, desired * 3 // 4)
            for near in range(position - 1, earliest - 1, -1):
                if offsets[near][1] in paragraph_ends:
                    position = near + 1
                    break
        start = offsets[offset][0]
        end = offsets[position - 1][1]
        part = text[start:end].strip()
        count = len(tokenizer.encode(part, add_special_tokens=False).ids)
        if MIN_TOKENS <= count <= MAX_TOKENS:
            yield part, count
        offset = position


def build_rows(documents: list[Document], tokenizer: Tokenizer, target: int) -> list[dict]:
    groups = defaultdict(deque)
    for doc in documents:
        digest = hashlib.sha256(doc.source.encode("utf-8")).hexdigest()[:14]
        chunks = list(split_chunks(doc.text, tokenizer, random.Random(digest)))
        if not chunks:
            continue
        rows = deque()
        for index, (part, tokens) in enumerate(chunks):
            rows.append(
                {
                    "id": f"contrast_{doc.domain}-{digest}-{index:03}",
                    "domain": f"contrast_{doc.domain}",
                    "subdomain": doc.subdomain,
                    "source": doc.source,
                    "license": doc.license,
                    "format": "raw",
                    "text": part,
                    "tokens": tokens,
                }
            )
        groups[doc.subdomain].append(rows)

    selected = []
    total = 0
    used_tokens = defaultdict(int)
    while groups and total < target:
        for group, sources in list(groups.items()):
            rows = sources.popleft()
            row = rows.popleft()
            source = row["source"]
            selected.append(row)
            total += row["tokens"]
            used_tokens[source] += row["tokens"]
            if rows and used_tokens[source] + rows[0]["tokens"] <= 15000:
                sources.append(rows)
            if not sources:
                del groups[group]
            if total >= target:
                break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CORPUS / "pools" / "subjects")
    parser.add_argument("--target", type=int, default=64000)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument(
        "--cache", type=Path, default=Path(tempfile.gettempdir()) / "ergo-subjects-wikimedia"
    )
    parser.add_argument("--shards", type=int, choices=range(1, 42), default=21)
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    args.output.mkdir(parents=True, exist_ok=True)
    documents, domains = gather(args.cache, args.shards)
    for domain in sorted(domains):
        rows = build_rows(documents[domain], tokenizer, args.target)
        if not rows:
            raise ValueError(f"No source text available for {domain}")
        filename = args.output / f"contrast_{domain}.jsonl"
        staging = filename.with_suffix(".jsonl.tmp")
        with staging.open("w", encoding="utf-8", newline="\n") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        staging.replace(filename)
        count = sum(row["tokens"] for row in rows)
        sources = len({row["source"] for row in rows})
        print(f"{domain:20} {len(rows):4} rows {count:7,} tokens {sources:3} sources", flush=True)


if __name__ == "__main__":
    main()
