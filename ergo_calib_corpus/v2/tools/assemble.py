"""Freeze source groups before sampling. Use complete rows, never join conversations."""

from pathlib import Path
import json, hashlib, random, collections, sys
from tokenizers import Tokenizer

v = Path(__file__).resolve().parents[1]
model = next((v.parents[1] / "models").glob("Ergo*"))
tok = Tokenizer.from_file(str(model / "tokenizer.json"))
quotas = dict(
    work=2000000,
    agentic=1000000,
    reason=500000,
    languages=500000,
    subjects=1000000,
    negative_languages=500000,
)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def dump(o):
    return json.dumps(o, ensure_ascii=False)


def group(r):
    if r.get("source_repository"):
        return r["source_repository"]
    if "group_id" in r:
        return r["group_id"]
    return r["source"]


def prepare():
    seen = set()
    ids = set()
    held = set()
    train = set()
    fit = collections.defaultdict(list)
    ev = collections.defaultdict(list)
    for p in sorted((v / "pools").glob("*/*.jsonl")):
        rows = collections.defaultdict(list)
        if not p.stat().st_size:
            continue
        for l in p.open(encoding="utf8"):
            r = json.loads(l)
            d = r["domain"]
            assert p.stem == d and r["id"] not in ids, (p, r["id"])
            ids.add(r["id"])
            r["text"] = r["text"].replace("\r", "")
            norm = sha(" ".join(r["text"].split()).encode())
            if norm in seen:
                continue
            seen.add(norm)
            if r["domain"] == "agentic":
                r["domain"] = "agentic_" + r["subdomain"]
            category = p.parent.name
            if d.startswith("contrast_lang_"):
                category = "negative_languages"
            if d in ("codex", "omp", "protected_formats"):
                category = "agentic"
            r["bucket"] = category
            r["split_group"] = sha(group(r).encode())
            rows[r["domain"]].append(r)
        for d, rr in rows.items():
            groups = collections.defaultdict(list)
            for r in rr:
                groups[r["split_group"]].append(r)
            pool = sum(r["tokens"] for r in rr)
            # Small sources such as RFCs can contribute one complete document.
            target = pool * 0.075
            done = 0
            for k in sorted(groups):
                items = groups[k]
                n = sum(r["tokens"] for r in items)
                if k in held or (
                    k not in train
                    and done < target
                    and n < pool * (0.45 if d == "tech_writing" else 0.24)
                ):
                    held.add(k)
                    ev[d] += items
                    done += n
                else:
                    train.add(k)
                    fit[d] += items
    assert not train & held
    return fit, ev


def select(pool, budget):
    # Water-fill quotas by domain with a small final exact sum solved by bitset DP.
    total = lambda rr: sum(r["tokens"] for r in rr)
    assert total(sum(pool.values(), [])) >= budget, (
        budget,
        [(k, total(v)) for k, v in pool.items()],
    )
    rng = random.Random(20261212)
    used = collections.Counter()
    for d, rr in pool.items():
        rng.shuffle(rr)
    order = []
    while pool:
        d = min(pool, key=lambda x: used[x])
        r = pool[d].pop()
        order.append(r)
        used[d] += r["tokens"]
        if not pool[d]:
            del pool[d]
    cut = 0
    n = 0
    while n + order[cut]["tokens"] <= budget:
        n += order[cut]["tokens"]
        cut += 1
        if n == budget:
            return order[:cut]
    for back in (18, 40, 80, 160):
        lo = max(cut - back, 0)
        tail = order[lo : cut + back * 2]
        target = budget - total(order[:lo])
        bits = [1]
        mask = (1 << (target + 1)) - 1
        for r in tail:
            bits.append((bits[-1] | (bits[-1] << r["tokens"])) & mask)
            if bits[-1] >> target:
                break
        if bits[-1] >> target:
            answer = order[:lo]
            for j in range(len(bits) - 2, -1, -1):
                if not (bits[j] >> target) & 1:
                    answer.append(tail[j])
                    target -= tail[j]["tokens"]
            assert target == 0 and total(answer) == budget
            return answer
    raise ValueError("no exact selection")


def write(name, rows):
    folder = v / name
    data = folder / "data"
    data.mkdir(parents=True, exist_ok=True)
    domains = collections.defaultdict(list)
    for r in rows:
        domains[r["domain"]].append(r)
    assert not set(p.stem for p in data.glob("*.jsonl")) - set(domains)
    meta = dict(
        tokenizer=dict(
            exact=True,
            sha256=sha((model / "tokenizer.json").read_bytes()),
            vocab_size=tok.get_vocab_size(),
        ),
        max_tokens_per_row=8192,
        groups={},
        domains={},
        totals={"rows": len(rows), "tokens": sum(r["tokens"] for r in rows)},
    )
    for d, rr in sorted(domains.items()):
        file = "data/" + d + ".jsonl"
        b = "".join(dump(r) + "\n" for r in rr).encode()
        assert b"\r" not in b
        (folder / file).write_bytes(b)
        g = (
            "contrast"
            if d.startswith("contrast_")
            else ("protected" if d == "protected_formats" or d.startswith("lang_") else "keep")
        )
        cnt = sum(r["tokens"] for r in rr)
        meta["domains"][d] = dict(
            group=g, rows=len(rr), file=file, tokens=cnt, sha256=sha(b), bucket=rr[0]["bucket"]
        )
        m = meta["groups"].setdefault(g, dict(rows=0, tokens=0))
        m["tokens"] += cnt
        m["rows"] += len(rr)
    meta["buckets"] = {}
    for cat in quotas:
        part = [r for r in rows if r["bucket"] == cat]
        meta["buckets"][cat] = dict(
            rows=len(part),
            tokens=sum(r["tokens"] for r in part),
            long_rows=sum(r["tokens"] >= 6000 for r in part),
        )
    meta["longest"] = max(r["tokens"] for r in rows)
    (folder / "manifest.json").write_bytes((json.dumps(meta, indent=2) + "\n").encode())
    print(name, meta["totals"], meta["longest"], meta["buckets"])


if __name__ == "__main__":
    fit, ev = prepare()
    train = []
    for cat, budget in quotas.items():
        pool = {d: list(rr) for d, rr in fit.items() if rr and rr[0]["bucket"] == cat}
        if not pool and "--preview" in sys.argv:
            continue
        rows = select(pool, budget)
        parts = collections.Counter()
        for r in rows:
            parts[r["domain"]] += r["tokens"]
        print(cat, dict(parts))
        train += rows
    if "--preview" not in sys.argv:
        test = sum(ev.values(), [])
        assert sum(r["tokens"] for r in train) == 5500000
        assert not {r["split_group"] for r in train} & {r["split_group"] for r in test}
        for r in train + test:
            assert (
                1 < len(tok.encode(r["text"], add_special_tokens=False).ids) == r["tokens"] <= 8192
            ), r["id"]
        write("eval", test)
        write("fit", train)
