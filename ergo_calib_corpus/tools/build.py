#!/usr/bin/env python3
"""Build the Ergo calibration/routing corpus.

Reads authored sources in ../src/<domain>/*.yaml, renders chat rows with
Ergo's own chat template, measures every row with Ergo's tokenizer, splits
raw text that runs past the row limit, and writes:

  ../data/<domain>.jsonl   one row per line:
                           {id, domain, subdomain, source, license, format, tokens, text}
  ../manifest.json         token counts per group, domain and subdomain

Source item schema (YAML list in each file):

  - id: ghidra-0001                # unique within the domain
    subdomain: ghidrascript_java
    source: authored-with-user     # or authored-draft, or a URL
    license: CC0-1.0
    format: chat                   # chat | raw
    toolset: codex                 # optional, name from src/_toolsets.yaml
    system: "..."                  # optional; template default is used if absent
    messages:                      # chat only
      - {role: user, content: "..."}
      - role: assistant
        reasoning: "..."           # goes in Ergo's reasoning block (<ctrl1>..<ctrl2>)
        content: "..."
        tool_calls: [{name: shell, arguments: {...}}]
      - {role: tool, content: "..."}
    text: "..."                    # raw only

Usage:  python tools/build.py [--model-dir DIR] [--max-tokens 2048]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import jinja2
import jinja2.ext
import yaml

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DATA = ROOT / "data"
DEFAULT_MODEL_DIR = ROOT.parent / "models" / "Ergo-EXL3-3.25bpw-HawkBearPig"
ROW_FIELDS = ("id", "domain", "subdomain", "source", "license", "format", "tokens", "text")


# ---------------------------------------------------------------- tokenizer
class Counter:
    """Ergo tokenizer if present, else a flagged character estimate."""

    def __init__(self, model_dir: Path):
        tj = model_dir / "tokenizer.json"
        self.exact = tj.exists()
        if self.exact:
            from tokenizers import Tokenizer

            self.tok = Tokenizer.from_file(str(tj))
            self.vocab = self.tok.get_vocab_size(with_added_tokens=True)
            self.sha = hashlib.sha256(tj.read_bytes()).hexdigest()
            for t in ("<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>"):
                ids = self.tok.encode(t, add_special_tokens=False).ids
                if len(ids) != 1:
                    sys.exit(f"tokenizer does not treat {t} as one token: {ids}")
        else:
            self.vocab, self.sha = None, None

    def ids(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def count(self, text: str) -> int:
        if self.exact:
            return len(self.ids(text))
        return max(1, round(len(text.encode("utf-8")) / 3.6))


# ---------------------------------------------------------------- template
def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    # Same behaviour as transformers' chat-template tojson filter.
    return json.dumps(
        value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
    )


def raise_exception(msg):
    raise jinja2.exceptions.TemplateError(msg)


def load_template(model_dir: Path) -> jinja2.Template:
    env = jinja2.Environment(
        trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols]
    )
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string((model_dir / "chat_template.jinja").read_text(encoding="utf-8"))


def to_openai_messages(item: dict) -> list[dict]:
    msgs = []
    if item.get("system"):
        msgs.append({"role": "system", "content": item["system"]})
    for i, m in enumerate(item["messages"]):
        role = m["role"]
        out = {"role": role, "content": m.get("content", "") or ""}
        if role == "assistant":
            out["reasoning_content"] = m.get("reasoning", "") or ""
            calls = []
            for j, c in enumerate(m.get("tool_calls") or []):
                calls.append(
                    {
                        "id": f"c{i}_{j}",
                        "type": "function",
                        "function": {"name": c["name"], "arguments": c.get("arguments", {})},
                    }
                )
            if calls:
                out["tool_calls"] = calls
        msgs.append(out)
    return msgs


def render_chat(tpl: jinja2.Template, item: dict, toolsets: dict) -> str:
    tools = None
    if item.get("toolset"):
        tools = [{"type": "function", "function": f} for f in toolsets[item["toolset"]]]
    return tpl.render(messages=to_openai_messages(item), tools=tools, add_generation_prompt=False)


# ---------------------------------------------------------------- splitting
def split_raw(text: str, counter: Counter, limit: int) -> list[str]:
    """Split on line boundaries so every piece fits; hard-split single long lines."""
    if counter.count(text) <= limit:
        return [text]
    pieces, cur, cur_n = [], [], 0
    for line in text.splitlines(keepends=True):
        n = counter.count(line)
        if n > limit:  # pathological single line
            if cur:
                pieces.append("".join(cur))
                cur, cur_n = [], 0
            step = max(1, len(line) * limit // (n + 1))
            for k in range(0, len(line), step):
                pieces.append(line[k : k + step])
            continue
        if cur_n + n > limit and cur:
            pieces.append("".join(cur))
            cur, cur_n = [], 0
        cur.append(line)
        cur_n += n
    if cur:
        pieces.append("".join(cur))
    # line-sum can undercount at joins; re-check and recurse on halves
    out = []
    for p in pieces:
        if counter.count(p) > limit and len(p) > 1:
            mid = p.rfind("\n", 0, len(p) // 2) + 1 or len(p) // 2
            out += split_raw(p[:mid], counter, limit) + split_raw(p[mid:], counter, limit)
        elif p.strip():
            out.append(p)
    return out


# ---------------------------------------------------------------- selection
def select_to_target(rows: list[dict], target: int) -> list[dict]:
    """Keep every authored row, then fill to target round-robin across subdomains.

    Order within a subdomain is a stable hash of the row id, so rebuilds are
    deterministic and the picks are spread across sources.
    """
    keep = [r for r in rows if str(r["source"]).startswith("authored")]
    total = sum(r["tokens"] for r in keep)
    groups = defaultdict(list)
    for r in rows:
        if not str(r["source"]).startswith("authored"):
            groups[r["subdomain"]].append(r)
    queues = [
        sorted(g, key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())
        for _, g in sorted(groups.items())
    ]
    picked = []
    while any(queues) and total < target:
        for q in queues:
            while q:
                r = q.pop(0)
                if total + r["tokens"] <= target:
                    picked.append(r)
                    total += r["tokens"]
                    break
    order = {id(r): i for i, r in enumerate(rows)}
    return sorted(keep + picked, key=lambda r: order[id(r)])


# ---------------------------------------------------------------- checks
def check_text_file(path: Path):
    b = path.read_bytes()
    if b.startswith(b"\xef\xbb\xbf"):
        sys.exit(f"{path}: has a UTF-8 BOM")
    if b"\r" in b:
        sys.exit(f"{path}: has CR characters; use LF line endings")
    b.decode("utf-8")


def write_lf(path: Path, text: str):
    path.write_bytes(text.encode("utf-8"))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument(
        "--no-cap", action="store_true", help="keep every row instead of trimming to target_tokens"
    )
    args = ap.parse_args()

    domains = yaml.safe_load((SRC / "_domains.yaml").read_text(encoding="utf-8"))
    toolsets = yaml.safe_load((SRC / "_toolsets.yaml").read_text(encoding="utf-8")) or {}
    counter = Counter(args.model_dir)
    tpl = load_template(args.model_dir)
    DATA.mkdir(exist_ok=True)

    manifest = {
        "tokenizer": {
            "exact": counter.exact,
            "file": str(args.model_dir / "tokenizer.json"),
            "sha256": counter.sha,
            "vocab_size": counter.vocab,
            "note": None
            if counter.exact
            else "tokenizer.json missing: counts are bytes/3.6 estimates",
        },
        "max_tokens_per_row": args.max_tokens,
        "groups": {},
        "domains": {},
        "totals": {"rows": 0, "tokens": 0},
    }
    errors, dropped = [], {}
    for domain, meta in domains.items():
        files = sorted((SRC / domain).glob("*.yaml")) if (SRC / domain).is_dir() else []
        rows, seen = [], set()
        for f in files:
            check_text_file(f)
            for item in yaml.safe_load(f.read_text(encoding="utf-8")) or []:
                iid = item["id"]
                if iid in seen:
                    errors.append(f"{f.name}: duplicate id {iid}")
                seen.add(iid)
                base = {
                    "domain": domain,
                    "subdomain": item["subdomain"],
                    "source": item["source"],
                    "license": item["license"],
                    "format": item["format"],
                }
                if item["format"] == "chat":
                    try:
                        text = render_chat(tpl, item, toolsets)
                    except Exception as e:  # noqa: BLE001
                        errors.append(f"{f.name}:{iid}: render failed: {e}")
                        continue
                    n = counter.count(text)
                    if n > args.max_tokens and item.get("drop_if_oversize"):
                        dropped[domain] = dropped.get(domain, 0) + 1
                        continue
                    if n > args.max_tokens:
                        errors.append(
                            f"{f.name}:{iid}: chat row is {n} tokens > {args.max_tokens}; trim or split it"
                        )
                        continue
                    rows.append({"id": iid, **base, "tokens": n, "text": text})
                elif item["format"] == "raw":
                    parts = split_raw(item["text"], counter, args.max_tokens)
                    for k, p in enumerate(parts):
                        rid = iid if len(parts) == 1 else f"{iid}.{k:02d}"
                        rows.append({"id": rid, **base, "tokens": counter.count(p), "text": p})
                else:
                    errors.append(f"{f.name}:{iid}: bad format {item['format']!r}")

        pool_rows, pool_tokens = len(rows), sum(r["tokens"] for r in rows)
        target = meta.get("target_tokens")
        if target and not args.no_cap and pool_tokens > target:
            rows = select_to_target(rows, target)

        out = DATA / f"{domain}.jsonl"
        if rows:
            write_lf(
                out,
                "".join(
                    json.dumps({k: r[k] for k in ROW_FIELDS}, ensure_ascii=False) + "\n"
                    for r in rows
                ),
            )
        elif out.exists():
            out.unlink()

        sub = defaultdict(lambda: {"rows": 0, "tokens": 0})
        fmt = defaultdict(int)
        for r in rows:
            sub[r["subdomain"]]["rows"] += 1
            sub[r["subdomain"]]["tokens"] += r["tokens"]
            fmt[r["format"]] += r["tokens"]
        dtok = sum(r["tokens"] for r in rows)
        group = meta["group"]
        manifest["domains"][domain] = {
            "group": group,
            "description": meta.get("description", ""),
            "target_tokens": meta.get("target_tokens"),
            "rows": len(rows),
            "tokens": dtok,
            "pool_rows": pool_rows,
            "pool_tokens": pool_tokens,
            "tokens_by_format": dict(fmt),
            "subdomains": dict(sorted(sub.items())),
            "file": f"data/{domain}.jsonl" if rows else None,
        }
        g = manifest["groups"].setdefault(group, {"rows": 0, "tokens": 0, "target_tokens": 0})
        g["rows"] += len(rows)
        g["tokens"] += dtok
        g["target_tokens"] += meta.get("target_tokens") or 0
        manifest["totals"]["rows"] += len(rows)
        manifest["totals"]["tokens"] += dtok

    write_lf(ROOT / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    w = max(len(d) for d in manifest["domains"])
    print(f"{'domain':<{w}}  group      rows   tokens   target     pool")
    for d, m in manifest["domains"].items():
        print(
            f"{d:<{w}}  {m['group']:<9} {m['rows']:>5} {m['tokens']:>8} {m['target_tokens'] or 0:>8} {m['pool_tokens']:>8}"
        )
    print(
        f"{'TOTAL':<{w}}  {'':<9} {manifest['totals']['rows']:>5} {manifest['totals']['tokens']:>8}"
    )
    print("tokenizer:", "exact" if counter.exact else "ESTIMATE (tokenizer.json not present)")
    if dropped:
        print("dropped oversize public chat rows:", dropped)
    manifest["dropped_oversize"] = dropped
    write_lf(ROOT / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    if errors:
        print("\nERRORS:", *errors, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
