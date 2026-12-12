#!/usr/bin/env python3
"""Fetch public filler for the Ergo corpus into src/<domain>/public_<n>_<kind>.yaml.

Sources are listed in src/_public_sources.yaml. Downloads are cached as plain
files under --cache (keep it outside the repo, e.g. a scratch folder); nothing
downloaded is executed or imported, only read as text.

Usage:  python -I tools/fetch_public.py --cache DIR [--only DOMAIN ...]
"""

from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
UA = "ergo-calib-corpus/0.1 (offline LLM calibration research)"


class Fetcher:
    """GET with an on-disk cache keyed by URL hash."""

    def __init__(self, cache: Path):
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        self.calls = 0

    def get(self, url: str) -> bytes:
        key = hashlib.sha256(url.encode()).hexdigest()[:24]
        p = self.cache / key
        if p.exists():
            return p.read_bytes()
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                    if r.headers.get("Content-Encoding") == "gzip":
                        data = gzip.decompress(data)
                break
            except urllib.error.HTTPError as e:
                if e.code == 404 or attempt == 5:
                    raise
                wait = int(e.headers.get("Retry-After") or 0) or (
                    20 * (attempt + 1) if e.code == 429 else 3 * (attempt + 1)
                )
                print(f"  retry in {wait}s {url}: {e}", file=sys.stderr)
                time.sleep(wait)
            except Exception as e:  # noqa: BLE001
                if attempt == 5:
                    raise
                print(f"  retry {url}: {e}", file=sys.stderr)
                time.sleep(3 * (attempt + 1))
        self.calls += 1
        p.write_bytes(data)
        (self.cache / "index.tsv").open("a", encoding="utf-8").write(f"{key}\t{len(data)}\t{url}\n")
        time.sleep(1.5 if "wikipedia.org" in url else 0.4)
        return data

    def json(self, url: str):
        return json.loads(self.get(url).decode("utf-8"))

    def text(self, url: str) -> str:
        return self.get(url).decode("utf-8", errors="replace")


def clean(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n").replace("﻿", "")
    s = "\n".join(line.rstrip() for line in s.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", s).strip() + "\n"


class HtmlToMd(HTMLParser):
    """Small Stack Exchange HTML -> Markdown converter (code blocks, lists, quotes)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.pre = 0
        self.list_stack: list[str] = []
        self.quote = 0

    def _nl(self, n=1):
        self.out.append("\n" * n)

    def handle_starttag(self, tag, attrs):
        if tag == "pre":
            self.pre += 1
            self._nl(2)
            self.out.append("```\n")
        elif tag == "code" and not self.pre:
            self.out.append("`")
        elif tag in ("p", "div"):
            self._nl(2)
        elif tag == "br":
            self._nl()
        elif tag in ("ul", "ol"):
            self.list_stack.append(tag)
            self._nl()
        elif tag == "li":
            self._nl()
            self.out.append(
                "  " * (len(self.list_stack) - 1)
                + ("1. " if self.list_stack[-1:] == ["ol"] else "- ")
            )
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._nl(2)
            self.out.append("#" * int(tag[1]) + " ")
        elif tag == "blockquote":
            self.quote += 1
            self._nl(2)
            self.out.append("> ")
        elif tag in ("strong", "b"):
            self.out.append("**")
        elif tag in ("em", "i"):
            self.out.append("*")
        elif tag == "hr":
            self._nl(2)
            self.out.append("---")
            self._nl(2)

    def handle_endtag(self, tag):
        if tag == "pre":
            self.pre -= 1
            if not "".join(self.out[-1:]).endswith("\n"):
                self.out.append("\n")
            self.out.append("```")
            self._nl(2)
        elif tag == "code" and not self.pre:
            self.out.append("`")
        elif tag in ("ul", "ol"):
            if self.list_stack:
                self.list_stack.pop()
            self._nl()
        elif tag == "blockquote":
            self.quote -= 1
            self._nl(2)
        elif tag in ("strong", "b"):
            self.out.append("**")
        elif tag in ("em", "i"):
            self.out.append("*")
        elif tag in ("p", "h1", "h2", "h3", "h4", "h5", "h6"):
            self._nl()

    def handle_data(self, data):
        if not self.pre:
            data = re.sub(r"\s+", " ", data)
            if self.quote:
                data = data.replace("\n", "\n> ")
        self.out.append(data)


def html_to_md(s: str) -> str:
    p = HtmlToMd()
    p.feed(s)
    p.close()
    return clean("".join(p.out))


SE_API = "https://api.stackexchange.com/2.3"
SE_INCLUDE = "question.body;question.answers;question.title;question.link;question.tags;answer.body;answer.score;answer.is_accepted"
MAX_QA_CHARS = 7000  # longer Q+A pairs would overflow a 2048-token row


def se_filter(f: Fetcher) -> str:
    url = f"{SE_API}/filters/create?" + urllib.parse.urlencode(
        {"include": SE_INCLUDE, "base": "withbody", "unsafe": "false"}
    )
    return f.json(url)["items"][0]["filter"]


def fetch_se(f: Fetcher, spec: dict, domain: str, seen: set) -> list[dict]:
    flt = se_filter(f)
    items = []
    for tag in spec["tags"]:
        url = f"{SE_API}/questions?" + urllib.parse.urlencode(
            {
                "site": spec["site"],
                "tagged": tag,
                "sort": "votes",
                "order": "desc",
                "pagesize": min(100, spec["n"] * 3),
                "filter": flt,
            }
        )
        data = f.json(url)
        if data.get("backoff"):
            time.sleep(int(data["backoff"]) + 1)
        print(
            f"  se {spec['site']}/{tag}: {len(data.get('items', []))} questions, quota {data.get('quota_remaining')}"
        )
        got = 0
        for q in data.get("items", []):
            if got >= spec["n"]:
                break
            if q["question_id"] in seen or not q.get("answers"):
                continue
            ans = sorted(
                q["answers"],
                key=lambda a: (a.get("is_accepted", False), a.get("score", 0)),
                reverse=True,
            )
            ans = [a for a in ans if a.get("score", 0) >= 1]
            if not ans:
                continue
            qtext = html.unescape(q["title"]) + "\n\n" + html_to_md(q["body"])
            atext = html_to_md(ans[0]["body"])
            if len(qtext) + len(atext) > MAX_QA_CHARS or len(atext) < 80:
                continue
            seen.add(q["question_id"])
            got += 1
            items.append(
                {
                    "id": f"{domain}-se-{spec['site'].split('.')[0]}-{q['question_id']}",
                    "subdomain": f"se_{spec['site'].replace('.', '_')}_{tag}".replace(
                        "+", "p"
                    ).replace("-", "_"),
                    "source": q["link"],
                    "license": "CC-BY-SA-4.0 (Stack Exchange; attribution via source URL)",
                    "format": "chat",
                    "drop_if_oversize": True,
                    "messages": [
                        {"role": "user", "content": qtext},
                        {"role": "assistant", "reasoning": "", "content": atext},
                    ],
                }
            )
    return items


def cut(text: str, max_chars: int) -> str:
    """Truncate at a line boundary."""
    if len(text) <= max_chars:
        return text
    i = text.rfind("\n", 0, max_chars)
    return text[: i if i > max_chars // 2 else max_chars] + "\n"


def wiki_api(lang: str, **params) -> str:
    params.update(format="json", formatversion="2")
    return f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)


def fetch_wiki(f: Fetcher, spec: dict, domain: str) -> list[dict]:
    items = []
    for en_title in spec["titles"]:
        links = f.json(
            wiki_api(
                "en",
                action="query",
                prop="langlinks",
                titles=en_title,
                lllimit="500",
                redirects="1",
            )
        )
        page = links["query"]["pages"][0]
        by_lang = {l["lang"]: l["title"] for l in page.get("langlinks", [])}
        by_lang["en"] = page["title"]
        for lang in spec["langs"]:
            title = by_lang.get(lang)
            if not title:
                print(f"  wiki {lang}: no article for {en_title!r}")
                continue
            data = f.json(
                wiki_api(
                    lang,
                    action="query",
                    prop="extracts",
                    explaintext="1",
                    titles=title,
                    redirects="1",
                )
            )
            text = clean(data["query"]["pages"][0].get("extract", ""))
            if len(text) < 500:
                continue
            slug = re.sub(r"[^a-z0-9]+", "_", en_title.lower()).strip("_")
            items.append(
                {
                    "id": f"{domain}-wiki-{lang}-{slug}",
                    "subdomain": f"wiki_{lang}",
                    "source": f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                    "license": "CC-BY-SA-4.0 (Wikipedia; attribution via source URL)",
                    "format": "raw",
                    "text": cut(text, spec["max_chars"]),
                }
            )
        print(f"  wiki {en_title!r}: done")
    return items


def fetch_github(f: Fetcher, spec: dict, domain: str) -> list[dict]:
    repo, ref = spec["repo"], spec["ref"]
    paths = list(spec.get("files", []))
    for d in spec.get("dirs", []):
        listing = f.json(f"https://api.github.com/repos/{repo}/contents/{d['dir']}?ref={ref}")
        names = sorted(
            e["path"]
            for e in listing
            if e["type"] == "file" and fnmatch.fnmatch(e["name"], d.get("glob", "*"))
        )
        n = d.get("n", len(names))
        if len(names) > n:  # spread the picks across the sorted listing
            names = [names[round(i * (len(names) - 1) / max(1, n - 1))] for i in range(n)]
        paths += names
    items = []
    for path in dict.fromkeys(paths):
        try:
            text = clean(f.text(f"https://raw.githubusercontent.com/{repo}/{ref}/{path}"))
        except Exception as e:  # noqa: BLE001
            print(f"  github {repo}/{path}: FAILED {e}")
            continue
        slug = re.sub(r"[^A-Za-z0-9]+", "_", path).strip("_")
        items.append(
            {
                "id": f"{domain}-gh-{slug}"[:120],
                "subdomain": f"code_{Path(path).suffix.lstrip('.') or 'txt'}",
                "source": f"https://github.com/{repo}/blob/{ref}/{path}",
                "license": spec["license"],
                "format": "raw",
                "text": cut(text, spec["max_chars"]),
            }
        )
    print(f"  github {repo}: {len(items)} files")
    return items


def fetch_url(f: Fetcher, spec: dict, domain: str) -> list[dict]:
    items = []
    for url in spec["urls"]:
        text = clean(f.text(url))
        sub = "rfc" if "rfc-editor" in url else "text"
        if spec.get("gutenberg"):
            sub = "gutenberg"
            m1, m2 = text.find("*** START OF"), text.find("*** END OF")
            if m1 >= 0 and m2 > m1:
                text = text[text.find("\n", m1) + 1 : m2]
            start = text.find("\n\n", len(text) // 10)  # skip front matter
            text = clean(text[max(0, start) :])
        slug = re.sub(r"[^a-z0-9]+", "_", url.rsplit("/", 1)[-1].lower()).strip("_")
        items.append(
            {
                "id": f"{domain}-url-{slug}",
                "subdomain": sub,
                "source": url,
                "license": spec["license"],
                "format": "raw",
                "text": cut(text, spec["max_chars"]),
            }
        )
    print(f"  url: {len(items)} documents")
    return items


def str_presenter(dumper, data):
    style = "|" if "\n" in data else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=style)


class BlockDumper(yaml.SafeDumper):
    pass


BlockDumper.add_representer(str, str_presenter)


def write_yaml(path: Path, items: list[dict], header: str):
    body = yaml.dump(items, Dumper=BlockDumper, allow_unicode=True, sort_keys=False, width=10_000)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((header + body).encode("utf-8"))


KINDS = {"se": fetch_se, "wiki": fetch_wiki, "github": fetch_github, "url": fetch_url}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()

    sources = yaml.safe_load((SRC / "_public_sources.yaml").read_text(encoding="utf-8"))
    f = Fetcher(args.cache)
    for domain, specs in sources.items():
        if args.only and domain not in args.only:
            continue
        print(f"[{domain}]")
        seen: set = set()
        for k, spec in enumerate(specs, 1):
            kind = spec["kind"]
            try:
                items = (
                    fetch_se(f, spec, domain, seen)
                    if kind == "se"
                    else KINDS[kind](f, spec, domain)
                )
            except Exception as e:  # noqa: BLE001
                print(f"  {kind} source {k} FAILED: {e}")
                continue
            out = SRC / domain / f"public_{k:02d}_{kind}.yaml"
            header = f"# Generated by tools/fetch_public.py from src/_public_sources.yaml ({domain} #{k}). Do not edit by hand.\n"
            if items:
                write_yaml(out, items, header)
            print(f"  -> {out.relative_to(ROOT)}: {len(items)} items")
    print(f"network calls: {f.calls}")


if __name__ == "__main__":
    main()
