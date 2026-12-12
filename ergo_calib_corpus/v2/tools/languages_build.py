"""Build the protected and contrast language pools from attributable Wikipedia text."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import random
import re
import time
from urllib.parse import unquote

import requests
import pyarrow.parquet as pq
from tokenizers import Tokenizer


V2 = Path(__file__).resolve().parents[1]
OUTPUT = V2 / "pools" / "languages"
ROOT = V2.parents[1]
KEPT = ("zh", "ru", "ar", "fa", "ko", "fr", "de", "ja")
CONTRAST = (
    "hu",
    "fi",
    "sv",
    "no",
    "da",
    "pl",
    "nl",
    "it",
    "pt",
    "es",
    "th",
    "vi",
    "id",
    "hi",
    "cs",
    "el",
    "tr",
    "uk",
)
WIKIDATA = "https://www.wikidata.org/w/api.php"
DATASET_URL = "https://huggingface.co/datasets/wikimedia/wikipedia"
TREE_URL = "https://huggingface.co/api/datasets/wikimedia/wikipedia/tree/main"
CURRENT_LICENSE = "CC-BY-SA-4.0 (Wikipedia contributors; source revision; plain-text excerpt)"
SNAPSHOT_LICENSE = (
    "CC-BY-SA-3.0 (Wikipedia contributors; source article; Wikimedia 2023-11-01 plain-text excerpt)"
)
AGENT = "ErgoCalibrationCorpus/2.0 (multilingual Wikipedia corpus research; https://huggingface.co/datasets/wikimedia/wikipedia)"

TOPICS = {
    "software": (
        "Operating system",
        "Compiler",
        "Database",
        "Lexical analysis",
        "Type system",
        "Concurrent computing",
        "Memory management",
        "Relational database",
        "Virtual memory",
        "Computer architecture",
        "Programming language",
        "Dynamic programming",
        "Garbage collection (computer science)",
        "Graph (abstract data type)",
        "Hash table",
        "Functional programming",
        "Binary search algorithm",
        "File system",
        "Version control",
        "Distributed computing",
    ),
    "electronics": (
        "Electrical engineering",
        "Semiconductor",
        "Integrated circuit",
        "Central processing unit",
        "Microcontroller",
        "Printed circuit board",
        "Analog-to-digital converter",
        "Digital signal processing",
        "Transistor",
        "Operational amplifier",
        "Electric motor",
        "Synchronous motor",
        "Transformer",
        "Logic gate",
        "Optical fiber",
        "Photodiode",
        "Inductor",
        "Electronic oscillator",
        "Voltage regulator",
        "Field-programmable gate array",
    ),
    "mathematics": (
        "Linear algebra",
        "Fourier transform",
        "Numerical analysis",
        "Probability theory",
        "Matrix (mathematics)",
        "Differential equation",
        "Finite element method",
        "Graph theory",
        "Calculus",
        "Complex number",
        "Vector space",
        "Numerical integration",
        "Interpolation",
        "Topology",
        "Bayes' theorem",
        "Mathematical optimization",
        "Statistics",
        "Normal distribution",
        "Monte Carlo method",
        "Eigenvalues and eigenvectors",
    ),
    "physics": (
        "Fluid dynamics",
        "Thermodynamics",
        "Electromagnetism",
        "Quantum mechanics",
        "Acoustics",
        "Wave",
        "Heat transfer",
        "Classical mechanics",
        "Statistical mechanics",
        "Solid-state physics",
        "Diffraction",
        "Refractive index",
        "Polarization (waves)",
        "Spectroscopy",
        "Optics",
        "Elasticity (physics)",
        "Kinematics",
        "Continuum mechanics",
        "Brownian motion",
        "Convection",
    ),
    "engineering": (
        "Mechanical engineering",
        "Control theory",
        "Robotics",
        "Materials science",
        "Computer-aided design",
        "Structural engineering",
        "Metallurgy",
        "Corrosion",
        "Civil engineering",
        "Machine tool",
        "3D printing",
        "Feedback",
        "Heat exchanger",
        "Geotechnical engineering",
        "Wind turbine",
        "Solar cell",
        "Gear",
        "Electric power transmission",
        "Automation",
        "Metrology",
    ),
}


def get_json(session, url, params):
    for attempt in range(4):
        try:
            response = session.get(url, params=params, timeout=(6, 22))
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))


class ParquetRanges(io.RawIOBase):
    def __init__(self, session, shard):
        self.session = session
        self.url = f"{DATASET_URL}/resolve/main/{shard['path']}"
        self.size = shard["size"]
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def read(self, size=-1):
        start = self.position
        end = self.size if size < 0 else min(start + size, self.size)
        if end <= start:
            return b""
        byte_range = f"{start}-{end - 1}"
        for attempt in range(3):
            try:
                response = self.session.get(
                    self.url,
                    params={"download": "true", "range_request": byte_range},
                    headers={"Range": f"bytes={byte_range}"},
                    stream=True,
                    timeout=(6, 22),
                )
                with response:
                    response.raise_for_status()
                    if response.headers.get("Content-Range") != f"bytes {byte_range}/{self.size}":
                        raise OSError(f"Unexpected HTTP range response for {self.url}")
                    data = response.content
                    if len(data) != end - start:
                        raise OSError(f"Incomplete HTTP range response for {self.url}")
                self.position = end
                return data
            except (OSError, requests.RequestException):
                if attempt == 2:
                    raise
                time.sleep(1.5 * (attempt + 1))


def session_for_source():
    session = requests.Session()
    session.headers["User-Agent"] = AGENT
    return session


def translations(session):
    result = {language: {} for language in KEPT}
    for topic, titles in TOPICS.items():
        entities = get_json(
            session,
            WIKIDATA,
            {
                "action": "wbgetentities",
                "format": "json",
                "sites": "enwiki",
                "titles": "|".join(titles),
                "props": "sitelinks",
                "sitefilter": "|".join(f"{language}wiki" for language in KEPT),
            },
        )["entities"]
        for language in KEPT:
            language_titles = sorted(
                {
                    entity["sitelinks"][f"{language}wiki"]["title"]
                    for entity in entities.values()
                    if f"{language}wiki" in entity.get("sitelinks", {})
                }
            )
            random.Random(f"Ergo v2 {language} {topic}").shuffle(language_titles)
            result[language][topic] = language_titles
    return result


def old_sources():
    result = set()
    for name in ("lang_keep", "contrast_lang"):
        with (V2.parent / "data" / f"{name}.jsonl").open(encoding="utf-8") as rows:
            for row in rows:
                source = json.loads(row)["source"]
                if ".wikipedia.org/wiki/" in source:
                    result.add(unquote(source).replace(" ", "_").split("#", 1)[0])
    return result


def text_parts(tokenizer, text):
    text = re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n").replace("\r", "\n")).strip()
    if (
        len(text) < 300
        or text.count("\ufffd") > 0
        or sum(character.isalpha() for character in text) < 0.48 * len(text)
    ):
        return
    encoded = tokenizer.encode(text, add_special_tokens=False)
    offsets = encoded.offsets
    if len(offsets) < 400:
        return
    if len(offsets) <= 6500:
        yield text, len(offsets)
        return
    start = 0
    for begin in range(0, len(offsets), 5300):
        if begin + 5300 >= len(offsets):
            end = len(text)
        else:
            end = offsets[begin + 5300][0]
            near_paragraph = text.rfind("\n\n", offsets[begin + 4700][0], end)
            if near_paragraph > start:
                end = near_paragraph
        chunk = text[start:end].strip()
        count = len(tokenizer.encode(chunk, add_special_tokens=False).ids)
        if 400 <= count <= 8192:
            yield chunk, count
        start = end


def article_rows(tokenizer, domain, subdomain, key, source, license_name, text):
    for part, (chunk, count) in enumerate(text_parts(tokenizer, text), 1):
        if part > 3:
            break
        yield {
            "id": f"{domain}-wiki-{key}-{part:02d}",
            "domain": domain,
            "subdomain": subdomain,
            "source": source,
            "license": license_name,
            "format": "raw",
            "text": chunk,
            "tokens": count,
        }


def add_rows(rows, new_rows, seen):
    added = 0
    for row in new_rows:
        digest = hashlib.sha256(row["text"].encode("utf-8")).digest()
        if digest not in seen:
            rows.append(row)
            seen.add(digest)
            added += row["tokens"]
    return added


def get_technical(language, titles, target, tokenizer, excluded):
    domain = f"lang_{language}"
    base = f"https://{language}.wikipedia.org"
    rows = []
    seen = set()
    articles = set()
    quota = target // len(titles)
    with session_for_source() as session:
        for topic, article_titles in titles.items():
            subtotal = 0
            for title in article_titles:
                canonical = f"{base}/wiki/{title.replace(' ', '_')}"
                if canonical in excluded:
                    continue
                try:
                    reply = get_json(
                        session,
                        f"{base}/w/api.php",
                        {
                            "action": "query",
                            "format": "json",
                            "formatversion": 2,
                            "titles": title,
                            "prop": "extracts|revisions",
                            "rvprop": "ids",
                            "redirects": 1,
                            "explaintext": 1,
                            "exsectionformat": "wiki",
                        },
                    )
                except requests.RequestException as error:
                    print(f"{domain}: {type(error).__name__} retrieving {title}", flush=True)
                    continue
                page = reply.get("query", {}).get("pages", [{}])[0]
                revisions = page.get("revisions", [])
                if not page.get("extract") or not revisions or page["pageid"] in articles:
                    continue
                articles.add(page["pageid"])
                revision = revisions[0]["revid"]
                source = f"{base}/w/index.php?oldid={revision}"
                candidates = article_rows(
                    tokenizer, domain, topic, revision, source, CURRENT_LICENSE, page["extract"]
                )
                subtotal += add_rows(rows, candidates, seen)
                if subtotal >= quota:
                    break
            print(f"{domain}: {topic} {subtotal:,} tokens", flush=True)
    return domain, rows


def get_contrast(language, _unused, target, tokenizer, excluded):
    domain = f"contrast_lang_{language}"
    rows = []
    seen = set()
    articles = set()
    count = 0
    rng = random.Random(f"Ergo v2 contrast {language}")
    with session_for_source() as session:
        shards = [
            item
            for item in get_json(session, f"{TREE_URL}/20231101.{language}", {})
            if item["path"].endswith(".parquet")
        ]
        rng.shuffle(shards)
        for shard in shards:
            with ParquetRanges(session, shard) as stream:
                parquet = pq.ParquetFile(stream, pre_buffer=True)
                groups = list(range(parquet.num_row_groups))
                rng.shuffle(groups)
                for index in groups:
                    batch = parquet.read_row_group(index, columns=["id", "url", "text"]).to_pylist()
                    rng.shuffle(batch)
                    subtotal = 0
                    for article in batch:
                        key = article["id"]
                        source = article["url"]
                        text = article["text"]
                        if (
                            key in articles
                            or unquote(source).replace(" ", "_") in excluded
                            or text.count("||") > 10
                        ):
                            continue
                        articles.add(key)
                        candidates = article_rows(
                            tokenizer, domain, "encyclopedic", key, source, SNAPSHOT_LICENSE, text
                        )
                        subtotal += add_rows(rows, candidates, seen)
                        if subtotal >= target // 5 or count + subtotal >= target:
                            break
                    count += subtotal
                    if count >= target:
                        return domain, rows
    return domain, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("protected", "contrast", "both"), default="both")
    parser.add_argument("--language", nargs="*")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--protected-target", type=int, default=91_000)
    parser.add_argument("--contrast-target", type=int, default=39_000)
    args = parser.parse_args()

    path = args.tokenizer or next((ROOT / "models").glob("Ergo*/tokenizer.json"))
    tokenizer = Tokenizer.from_file(str(path))
    excluded = old_sources()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    todo = []
    with session_for_source() as metadata_session:
        if args.group in ("protected", "both"):
            names = translations(metadata_session)
            todo.extend(
                (get_technical, language, names[language], args.protected_target)
                for language in KEPT
            )
        if args.group in ("contrast", "both"):
            todo.extend(
                (get_contrast, language, None, args.contrast_target) for language in CONTRAST
            )

    with ThreadPoolExecutor(max_workers=12) as pool:
        jobs = [
            pool.submit(function, language, params, target, tokenizer, excluded)
            for function, language, params, target in todo
            if not args.language or language in args.language
        ]
        for job in as_completed(jobs):
            domain, rows = job.result()
            if not rows:
                raise RuntimeError(f"{domain} retrieved no usable rows")
            out = OUTPUT / f"{domain}.jsonl"
            staging = out.with_suffix(".jsonl.tmp")
            with staging.open("w", encoding="utf-8", newline="\n") as file:
                for row in rows:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
            staging.replace(out)
            print(
                f"{domain}: {len(rows)} rows, {sum(row['tokens'] for row in rows):,} tokens",
                flush=True,
            )


if __name__ == "__main__":
    main()
