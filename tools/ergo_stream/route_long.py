"""Long-context run. Two alternating state files, bounded masks and slice-wise route writes."""

from pathlib import Path
import argparse, os, json, hashlib, time
import numpy as np
import torch
import route_pass as rp
from transformers import AutoConfig
from tokenizers import Tokenizer


class SmallCache(rp.Masks):
    def get(self, B, T):
        if (B, T) not in self.cache:
            self.cache.clear()
        return super().get(B, T)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    for k in ("corpus", "out", "state"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--stop-after-layer", type=int, default=63)
    ap.add_argument("--chunk-tokens", type=int, default=65536)
    ap.add_argument("--attn-tokens", type=int, default=8192)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.80, rp.DEV)
    torch.backends.cuda.matmul.allow_tf32 = False
    pack, out = args.pack, args.out
    cfg = AutoConfig.from_pretrained(str(pack))
    cfg._attn_implementation = "sdpa"
    (out / "routes").mkdir(exist_ok=True, parents=True)
    path = out / "progress.json"
    identity = dict(
        state=str(args.state.resolve()),
        pack=str(pack.resolve()),
        chunk=args.chunk_tokens,
        attention=args.attn_tokens,
        sources={
            str(f.resolve()): digest(f)
            for f in [
                Path(__file__),
                Path(rp.__file__),
                Path(__file__).with_name("exl3_mul1.py"),
                pack / "config.json",
                pack / "tokenizer.json",
                pack / "SHA256SUMS",
                *sorted(args.corpus.glob("*.jsonl")),
            ]
        },
        weights={
            f.name: [f.stat().st_size, f.stat().st_mtime_ns]
            for f in sorted(pack.glob("*.safetensors"))
        },
    )
    token = Tokenizer.from_file(str(pack / "tokenizer.json"))
    rows = []
    for f in sorted(args.corpus.glob("*.jsonl")):
        with f.open(encoding="utf8") as stream:
            for line in stream:
                r = json.loads(line)
                ids = token.encode(r["text"], add_special_tokens=False).ids
                if not 2 <= len(ids) <= 8192 or len(ids) != r["tokens"]:
                    raise ValueError(r["id"])
                rows.append(
                    dict(
                        id=r["id"],
                        domain=r["domain"],
                        subdomain=r["subdomain"],
                        length=len(ids),
                        ids=ids,
                    )
                )
    assert rows and len({r["id"] for r in rows}) == len(rows)
    rows.sort(key=lambda r: (-r["length"], r["id"]))
    n = 0
    for r in rows:
        r["offset"] = n
        n += r["length"]
    plans = rp.plan_chunks(rows, args.chunk_tokens, args.attn_tokens)
    rp.log("rows", len(rows), "tokens", n, "chunks", len(plans), "longest", rows[0]["length"])
    paths = [Path(str(args.state) + s) for s in (".a", ".b")]
    marker = out / "identity.json"
    if marker.exists():
        if json.loads(marker.read_text()) != identity:
            raise ValueError("Inputs changed. Use fresh output and state.")
    else:
        if path.exists() or any(f.exists() for f in paths):
            raise ValueError("Unowned state or progress")
        save(marker, identity)
    progress = (
        json.loads(path.read_text())
        if path.exists()
        else dict(layer=-1, embedded=False, chunks_done=[], cur_layer=None)
    )
    if progress["embedded"] and any(
        not f.exists() or f.stat().st_size != n * rp.HID * 4 for f in paths
    ):
        raise RuntimeError("Residual state missing or wrong length")
    (out / "rows.jsonl").write_bytes(
        "".join(
            json.dumps({k: v for k, v in r.items() if k != "ids"}) + "\n" for r in rows
        ).encode()
    )
    buf = max(p["z"] - p["a"] for p in plans)
    states = [rp.StateFile(f, n, buf) for f in paths]
    if not progress["embedded"]:
        off, dt, shape = rp.tensor_region(pack / "top.safetensors", "tok_embeddings.weight")
        assert dt == "F32" and shape == [cfg.vocab_size, rp.HID]
        emb = np.memmap(
            pack / "top.safetensors", dtype=np.float32, mode="r", offset=off, shape=tuple(shape)
        )
        for i, p in enumerate(plans):
            ids = np.concatenate([np.asarray(rows[j]["ids"]) for j in p["rows"]])
            uniq, inv = np.unique(ids, return_inverse=True)
            states[0].write_host(p["a"], emb[uniq][inv])
            rp.log("embedded", i + 1, "/", len(plans))
        states[0].sync()
        del emb
        progress["embedded"] = True
        save(path, progress)
    masks = SmallCache(cfg)
    for l in range(progress["layer"] + 1, min(cfg.num_hidden_layers, args.stop_after_layer + 1)):
        start = time.time()
        src, dst = states[l % 2], states[(l + 1) % 2]
        layer = rp.Layer(cfg, l, pack / f"layer-{l:03d}.safetensors")
        done = set(progress["chunks_done"])
        if done and progress["cur_layer"] != l:
            raise ValueError(progress)
        if layer.sparse:
            arrays = []
            for ext, dtype in [("idx", np.uint8), ("w", np.float16)]:
                f = out / "routes" / f"layer-{l:02d}.{ext}.npy"
                arr = np.lib.format.open_memmap(
                    f, mode="r+" if done else "w+", dtype=dtype, shape=(n, rp.TOPK)
                )
                assert arr.shape == (n, 8) and arr.dtype == dtype
                arrays.append(arr)
        for i, p in enumerate(plans):
            if i in done:
                continue
            a, z = p["a"], p["z"]
            h = src.read(a, z)
            rp.attention_half(layer, masks, h, rows, p, a)
            res = rp.ffn_half(layer, h)
            if not torch.isfinite(h).all():
                raise ValueError((l, i))
            dst.write(a, h)
            del h
            if res is not None:
                for arr, part in zip(arrays, res):
                    arr[a:z] = part
                    arr.flush()
            dst.sync()
            done.add(i)
            progress.update(cur_layer=l, chunks_done=sorted(done))
            save(path, progress)
            torch.cuda.empty_cache()
            rp.log(
                f"layer {l} chunk {i + 1}/{len(plans)} elapsed {time.time() - start:.1f}s peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
            )
        progress.update(layer=l, cur_layer=None, chunks_done=[])
        save(path, progress)
        del layer
        masks.cache.clear()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    if progress["layer"] == 63:
        rp.write_counts(out, rows, n, range(1, 64))
        rp.log("route counts complete")
        save(out / "eval.json", rp.evaluate(pack, states[0], rows, plans, sub=1024))
        rp.log("baseline evaluation complete")


if __name__ == "__main__":
    main()
