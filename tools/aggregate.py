"""Export domain aggregates from a completed run. Never copies rows or per-token routes."""

import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


def export(run, corpus, tokenizer, out):
    progress = json.loads((run / "progress.json").read_text())
    if progress["layer"] != 63 or progress.get("cur_layer") is not None:
        raise ValueError("Incomplete run")
    meta = json.loads((corpus / "manifest.json").read_text(encoding="utf8"))["domains"]
    domains = sorted(meta)
    kept = [d for d in domains if meta[d]["group"] != "contrast"]
    rows = [
        json.loads(line) for line in (run / "rows.jsonl").read_text(encoding="utf8").splitlines()
    ]
    n = sum(r["length"] for r in rows)
    tok = Tokenizer.from_file(str(tokenizer))
    labels = np.full(n, -1, np.int32)
    tool = np.zeros(n, bool)
    rng = np.random.default_rng(1212)
    for i, d in enumerate(kept + sorted(set(domains) - set(kept))):
        with (corpus / meta[d]["file"]).open(encoding="utf8") as f:
            texts = {r["id"]: r["text"] for r in map(json.loads, f)}
        rr = [r for r in rows if r["domain"] == d]
        if len(rr) != len(texts) or len(rr) < 2:
            raise ValueError(f"{d} needs the full corpus and at least two rows")
        for j, r in enumerate(rng.permutation(rr)):
            a, z = r["offset"], r["offset"] + r["length"]
            labels[a:z] = 2 * domains.index(d) + int(j % 5 == 0)
            text = texts[r["id"]]
            if i < len(kept) and "<ctrl3>" in text:
                ids = np.array(tok.encode(text, add_special_tokens=False).ids)
                if ids.size != z - a:
                    raise ValueError("Tokenizer mismatch")
                starts = np.flatnonzero(ids == tok.token_to_id("<ctrl3>"))
                ends = np.flatnonzero(ids == tok.token_to_id("<ctrl4>"))
                for first, last in zip(starts, ends, strict=True):
                    if last <= first:
                        raise ValueError("Bad tool boundaries")
                    tool[a + first : a + last + 1] = True
    if np.min(labels) < 0:
        raise ValueError("Unassigned tokens")
    mass = np.empty((63, len(domains), 2, 256))
    tool_mass = np.empty((63, 2, 256))
    counts = json.loads((run / "route_counts.json").read_text())["weight_by_domain"]
    for layer in range(63):
        prefix = run / "routes" / f"layer-{layer + 1:02d}"
        idx, w = [np.load(f"{prefix}.{ext}.npy", mmap_mode="r") for ext in ["idx", "w"]]
        if idx.shape != w.shape or idx.shape != (n, 8):
            raise ValueError("Bad route shape")
        keys = 256 * labels[:, None] + idx
        mass[layer] = np.bincount(keys.ravel(), w.ravel(), minlength=len(domains) * 512).reshape(
            -1, 2, 256
        )
        keys = 256 * (labels[tool, None] % 2) + idx[tool]
        tool_mass[layer] = np.bincount(keys.ravel(), w[tool].ravel(), minlength=512).reshape(2, 256)
        np.testing.assert_allclose(
            mass[layer].sum(1).round(4), [counts[d][layer] for d in domains], atol=0.00011, rtol=0
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        domains=domains,
        keep=[d in kept for d in domains],
        tokens=np.bincount(labels).reshape(-1, 2),
        mass=mass,
        tool_mass=tool_mass,
        tool_tokens=np.bincount(labels[tool] % 2, minlength=2),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "corpus", "tokenizer", "out"):
        ap.add_argument(arg, type=Path)
    export(**vars(ap.parse_args()))
