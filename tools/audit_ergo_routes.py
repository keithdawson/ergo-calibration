"""CPU-only route verification. Optional non-contrast counts.
Run from the repository root. No files are changed unless --prior-out is passed.
"""

import argparse
import json
from pathlib import Path
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(run, manifest, prior):
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    prog = read(run / "progress.json")
    rows = [json.loads(s) for s in (run / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    domains = sorted({r["domain"] for r in rows})
    meta = read(manifest)["domains"]
    require(set(domains) <= meta.keys(), "unregistered domain")
    total = 0
    seen = set()
    for row in rows:
        key = (row["domain"], row["id"])
        require(
            key not in seen and row["offset"] == total and row["length"] >= 2, "invalid row layout"
        )
        seen.add(key)
        total += row["length"]
    require(total > 0, "no rows")
    by_token = np.repeat([domains.index(r["domain"]) for r in rows], [r["length"] for r in rows])
    lengths = np.bincount(by_token)
    last = prog["layer"]
    require(1 <= last <= 63, "no completed routed layers or invalid layer")
    complete = last == 63 and prog.get("cur_layer") is None and not prog["chunks_done"]
    if prior:
        require(complete, "partial run cannot supply placement")
        require(
            set(meta) == set(domains)
            and all(meta[d]["tokens"] == n for d, n in zip(domains, lengths)),
            "full manifest token coverage required for placement",
        )
        expected = {}
        for d in domains:
            for line in (manifest.parent / meta[d]["file"]).read_text(encoding="utf-8").split("\n"):
                if line:
                    r = json.loads(line)
                    expected[d, r["id"]] = r["tokens"]
        require(
            expected == {(r["domain"], r["id"]): r["length"] for r in rows}, "manifest row mismatch"
        )
    counts = read(run / "route_counts.json") if complete else None
    if counts:
        require(counts["tokens_by_domain"] == dict(zip(domains, lengths)), "token totals differ")
    selected = [i for i, d in enumerate(domains) if meta[d]["group"] in ("keep", "protected")]
    placement = []
    for layer in range(1, last + 1):
        base = run / "routes" / f"layer-{layer:02}"
        idx, w = (np.load(str(base) + suffix, mmap_mode="r") for suffix in (".idx.npy", ".w.npy"))
        require(
            idx.shape == w.shape == (total, 8) and idx.dtype == np.uint8 and w.dtype == np.float16,
            f"layer {layer} shape or dtype",
        )
        require(
            np.isfinite(w).all() and (w >= 0).all() and (w.sum(1) > 0).all(),
            f"layer {layer} weights",
        )
        require(
            (np.diff(np.sort(idx, axis=1), axis=1) != 0).all(), f"layer {layer} repeated expert"
        )
        keys = (256 * by_token[:, None] + idx).ravel()

        def reduce(weights=None):
            return np.bincount(keys, weights, minlength=len(domains) * 256).reshape(-1, 256)

        hits = reduce()
        if complete:
            mass = reduce(w.ravel())
            for i, d in enumerate(domains):
                require(
                    np.array_equal(hits[i], counts["counts_by_domain"][d][layer - 1]),
                    f"layer {layer} {d} hits",
                )
                require(
                    np.array_equal(mass[i].round(4), counts["weight_by_domain"][d][layer - 1]),
                    f"layer {layer} {d} mass",
                )
            require(
                np.array_equal(hits.sum(0), counts["counts_all"][layer - 1]), f"layer {layer} total"
            )
        placement.append(hits[selected].sum(0).tolist())
    print(
        f"{total:,} tokens, {last}/63 routed layers verified, {len(domains)} domains, complete={complete}"
    )
    if prior:
        with prior.open("x", encoding="utf-8", newline="\n") as f:
            json.dump({"counts_all": placement}, f)
            f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--manifest", type=Path, default=Path("ergo_calib_corpus/manifest.json"))
    p.add_argument("--prior-out", type=Path)
    args = p.parse_args()
    try:
        audit(args.run, args.manifest, args.prior_out)
    except ValueError as exc:
        p.error(str(exc))
