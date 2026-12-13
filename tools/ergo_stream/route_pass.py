"""Forward math and state I/O for route_long.py. Use that entry point for checkpointing."""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ergo_stream.exl3_mul1 import reconstruct  # noqa: E402

DEV = torch.device("cuda:0")
BF16 = torch.bfloat16
HID = 8192
TOPK = 8
N_EXP = 256
REPO_ROOT = Path(__file__).resolve().parents[2]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


TM: dict[str, float] = defaultdict(float)


class tm:
    """Accumulate GPU-synchronized wall time per phase into TM (reported per layer)."""

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        torch.cuda.synchronize()
        self.t0 = time.perf_counter()

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        TM[self.name] += time.perf_counter() - self.t0


# ------------------------------------------------------------------------------------------ corpus
def load_rows(
    corpus: Path, tok_path: Path, max_len: int, max_rows: int | None, domains: set[str] | None
):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    rows = []
    for fn in sorted(corpus.glob("*.jsonl")):
        for line in fn.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if domains and r["domain"] not in domains:
                continue
            rows.append(r)
    if max_rows:
        # spread a small test sample across domains
        by_dom = defaultdict(list)
        for r in rows:
            by_dom[r["domain"]].append(r)
        pick, i = [], 0
        while len(pick) < max_rows and any(by_dom.values()):
            for d in sorted(by_dom):
                if by_dom[d] and len(pick) < max_rows:
                    pick.append(by_dom[d].pop(0))
            i += 1
        rows = pick
    out, skipped = [], 0
    for r in rows:
        ids = tok.encode(r["text"], add_special_tokens=False).ids
        if len(ids) < 2 or len(ids) > max_len:
            skipped += 1
            continue
        out.append(
            {"id": r["id"], "domain": r["domain"], "subdomain": r.get("subdomain", ""), "ids": ids}
        )
    out.sort(key=lambda r: (-len(r["ids"]), r["id"]))
    off = 0
    for r in out:
        r["offset"], r["length"] = off, len(r["ids"])
        off += r["length"]
    return out, off, skipped


def plan_chunks(rows, chunk_tokens: int, attn_tokens: int):
    """Chunks of whole rows (contiguous in state order); each chunk split into padded attention batches."""
    chunks, cur, cur_tok = [], [], 0
    for i, r in enumerate(rows):
        if cur and cur_tok + r["length"] > chunk_tokens:
            chunks.append(cur)
            cur, cur_tok = [], 0
        cur.append(i)
        cur_tok += r["length"]
    if cur:
        chunks.append(cur)
    plans = []
    for ch in chunks:
        batches, b = [], []
        for i in ch:  # rows are sorted longest first, so the first row of a batch sets its length
            if b and (len(b) + 1) * rows[b[0]]["length"] > attn_tokens:
                batches.append(b)
                b = []
            b.append(i)
        if b:
            batches.append(b)
        a = rows[ch[0]]["offset"]
        z = rows[ch[-1]]["offset"] + rows[ch[-1]]["length"]
        plans.append({"rows": ch, "a": a, "z": z, "batches": batches})
    return plans


# ------------------------------------------------------------------------------------------ state
class StateFile:
    """fp32 residual stream [N, H] in a flat file, moved through one pinned host buffer with plain
    sequential reads and writes (a memmap over a 28 GiB file thrashes the page cache and stalls on
    QLC drives). Put it on a fast TLC NVMe drive."""

    PIECE = 256 << 20

    def __init__(self, path: Path, n_tokens: int, max_chunk: int):
        size = n_tokens * HID * 4
        exists = path.exists() and path.stat().st_size == size
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "r+b" if exists else "w+b", buffering=0)
        if not exists:
            self.f.truncate(size)
        self.existed = exists
        self.buf = torch.empty((max_chunk, HID), dtype=torch.float32, pin_memory=True)
        self.np = self.buf.numpy()

    def _io(self, a: int, n: int, write: bool):
        mv = memoryview(self.np[:n]).cast("B")
        self.f.seek(a * HID * 4)
        pos = 0
        while pos < len(mv):
            piece = mv[pos : pos + self.PIECE]
            k = self.f.write(piece) if write else self.f.readinto(piece)
            if not k:
                raise IOError(f"state {'write' if write else 'read'} stalled at {a}+{pos}")
            pos += k

    def prefetch(self, a: int, z: int):
        self._io(a, z - a, write=False)

    def upload(self, n: int) -> torch.Tensor:
        return self.buf[:n].to(DEV, non_blocking=False)

    def read(self, a: int, z: int) -> torch.Tensor:
        self.prefetch(a, z)
        return self.upload(z - a)

    def stage(self, h: torch.Tensor):
        self.buf[: h.shape[0]].copy_(h, non_blocking=False)

    def persist(self, a: int, z: int):
        self._io(a, z - a, write=True)

    def write_host(self, a: int, arr: np.ndarray):
        n = arr.shape[0]
        self.np[:n] = arr
        self._io(a, n, write=True)

    def sync(self):
        os.fsync(self.f.fileno())


# ------------------------------------------------------------------------------------------ pack
def tensor_region(path: Path, key: str):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    m = hdr[key]
    return 8 + n + m["data_offsets"][0], m["dtype"], m["shape"]


def recon_linear(f, name: str) -> torch.Tensor:
    """EXL3 matrix -> nn.Linear weight [out, in] bf16 on the GPU."""
    tr, su, sv = (f.get_tensor(f"{name}.{s}") for s in ("trellis", "suh", "svh"))
    w = reconstruct(tr, su, sv, dtype=BF16)
    return w.T.contiguous()


class Layer:
    """One decoder layer: transformers modules for everything but the routed experts, whose EXL3
    tensors stay compressed on the GPU and are reconstructed one expert at a time."""

    def __init__(self, config, idx: int, path: Path):
        from transformers.models.ergo.modeling_ergo import ErgoDecoderLayer

        self.idx = idx
        self.sparse = config.mlp_layer_types[idx] != "dense"
        self.lt = config.layer_types[idx]
        p = f"layers.{idx}."
        with safe_open(str(path), framework="pt", device=str(DEV)) as f:
            g = f.get_tensor
            sd = {
                "input_layernorm.weight": g(p + "attention_norm.weight"),
                "post_attention_layernorm.weight": g(p + "post_attention_norm.weight"),
                "pre_feedforward_layernorm.weight": g(p + "ffn_norm.weight"),
                "post_feedforward_layernorm.weight": g(p + "post_ffn_norm.weight"),
                "attention_residual_gate.weight": g(p + "post_attention_residual.scale"),
                "feedforward_residual_gate.weight": g(p + "post_ffn_residual.scale"),
                "self_attn.qkv_proj.weight": recon_linear(f, p + "attention.wqkv"),
                "self_attn.o_proj.weight": recon_linear(f, p + "attention.wo"),
                "self_attn.q_norm.weight": g(p + "attention.q_norm.weight"),
                "self_attn.k_norm.weight": g(p + "attention.k_norm.weight"),
            }
            self.experts = None
            if self.sparse:
                sd.update(
                    {
                        "mlp.gate.linear.weight": g(p + "feed_forward.gate_kernel")
                        .T.contiguous()
                        .float(),
                        "mlp.gate.e_score_correction_bias": g(p + "feed_forward.router_bias"),
                        "mlp.experts.post_expert_norm.weight": g(
                            p + "feed_forward.expert_output_norm.scale"
                        ),
                        "mlp.shared_experts.up_proj.weight": recon_linear(
                            f, p + "feed_forward.shared_up_proj"
                        ),
                        "mlp.shared_experts.down_proj.weight": recon_linear(
                            f, p + "feed_forward.shared_down_proj"
                        ),
                        "mlp.shared_experts.norm.weight": g(
                            p + "feed_forward.shared_expert_output_norm.scale"
                        ),
                    }
                )
                self.experts = [
                    {
                        m: tuple(
                            g(f"{p}feed_forward.{m}.{e}.{s}") for s in ("trellis", "suh", "svh")
                        )
                        for m in ("up_proj", "down_proj")
                    }
                    for e in range(N_EXP)
                ]
                self.bits = {
                    "up": self.experts[0]["up_proj"][0].shape[2] // 16,
                    "down": self.experts[0]["down_proj"][0].shape[2] // 16,
                }
            else:
                sd.update(
                    {
                        "mlp.up_proj.weight": recon_linear(f, p + "feed_forward.up"),
                        "mlp.down_proj.weight": recon_linear(f, p + "feed_forward.down"),
                    }
                )
        with torch.device("meta"):
            mod = ErgoDecoderLayer(config, idx)
        res = mod.load_state_dict(sd, strict=False, assign=True)
        allowed = {"mlp.experts.up_proj", "mlp.experts.down_proj"} if self.sparse else set()
        assert set(res.missing_keys) <= allowed and not res.unexpected_keys, res
        mod.eval()
        self.m = mod

    def expert_weights(self, e: int):
        up = reconstruct(*self.experts[e]["up_proj"], dtype=BF16)  # [H, I]
        dn = reconstruct(*self.experts[e]["down_proj"], dtype=BF16)  # [I, H]
        return up, dn


class Masks:
    def __init__(self, config):
        from transformers.models.ergo.modeling_ergo import ErgoRotaryEmbedding

        self.config = config
        self.rot = ErgoRotaryEmbedding(config).to(DEV)
        self.cache = {}

    def get(self, B: int, T: int):
        key = (B, T)
        if key not in self.cache:
            from transformers.masking_utils import (
                create_causal_mask,
                create_sliding_window_causal_mask,
            )

            dummy = torch.zeros(B, T, 1, dtype=torch.float32, device=DEV)
            pos = torch.arange(T, device=DEV).unsqueeze(0)
            kw = dict(
                config=self.config,
                inputs_embeds=dummy,
                attention_mask=None,
                cache=None,
                position_ids=pos,
            )
            masks = {
                "full_attention": create_causal_mask(**kw),
                "sliding_attention": create_sliding_window_causal_mask(**kw),
            }
            pe = {lt: self.rot(dummy, pos, lt) for lt in self.rot.rope_type}
            if len(self.cache) > 64:
                self.cache.clear()
            self.cache[key] = (masks, pe, pos)
        return self.cache[key]


# ------------------------------------------------------------------------------------------ forward
@torch.no_grad()
def attention_half(L: Layer, masks: Masks, h: torch.Tensor, rows, plan, base: int):
    """h: fp32 [n, H] flat chunk; updates it in place, one padded batch of rows at a time."""
    m = L.m
    for batch in plan["batches"]:
        T = rows[batch[0]]["length"]
        B = len(batch)
        hb = torch.zeros(B, T, HID, dtype=torch.float32, device=DEV)
        for bi, ri in enumerate(batch):
            o, n = rows[ri]["offset"] - base, rows[ri]["length"]
            hb[bi, :n] = h[o : o + n]
        mk, pe, pos = masks.get(B, T)
        x = m.input_layernorm(hb).to(BF16)
        x, _ = m.self_attn(
            hidden_states=x,
            position_embeddings=pe.get(L.lt),
            attention_mask=mk[L.lt],
            cache=None,
            position_ids=pos,
        )
        x = m.post_attention_layernorm(x.float())
        hb = m.attention_residual_gate(x, hb)
        for bi, ri in enumerate(batch):
            o, n = rows[ri]["offset"] - base, rows[ri]["length"]
            h[o : o + n] = hb[bi, :n]
        del hb, x


@torch.no_grad()
def routed_experts(L: Layer, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, sub: int = 8192):
    """ErgoExperts.forward, grouped by expert: relu2(x @ up) @ down in bf16, per-expert RMSNorm with the
    expert's scale (rounded to bf16), then the routing-weighted sum over the token's 8 routes in fp32."""
    n = x.shape[0]
    norm = L.m.mlp.experts.post_expert_norm
    acc = torch.zeros(n, HID, dtype=torch.float32, device=DEV)
    flat_e = idx.reshape(-1)
    tok = torch.arange(n, device=DEV).repeat_interleave(TOPK)
    order = torch.argsort(flat_e, stable=True)
    es, counts = torch.unique_consecutive(flat_e[order], return_counts=True)
    tok_s, w_s = tok[order], w.reshape(-1)[order]
    start = 0
    for e, c in zip(es.tolist(), counts.tolist()):
        with tm("decode"):
            up, dn = L.expert_weights(e)
        with tm("experts"):
            for s0 in range(start, start + c, sub):
                s1 = min(start + c, s0 + sub)
                r, ww = tok_s[s0:s1], w_s[s0:s1]
                a = F.relu(x[r] @ up)
                y = torch.square_(a) @ dn
                del a
                y = (F.rms_norm(y.float(), (HID,), eps=norm.eps) * norm.weight[e]).to(BF16)
                acc.index_add_(0, r, y.float().mul_(ww.unsqueeze(1)))
                del y
        del up, dn
        start += c
    return acc.to(BF16)


@torch.no_grad()
def ffn_half(L: Layer, h: torch.Tensor, sub: int = 16384):
    """In place on fp32 h [n, H]. Returns (idx uint8 [n, 8], w fp16 [n, 8]) for sparse layers."""
    m = L.m
    n = h.shape[0]
    if not L.sparse:
        for s0 in range(0, n, sub):
            s1 = min(n, s0 + sub)
            x = m.pre_feedforward_layernorm(h[s0:s1]).to(BF16)
            y = m.post_feedforward_layernorm(m.mlp(x).float())
            h[s0:s1] = m.feedforward_residual_gate(y, h[s0:s1])
        return None
    with tm("router"):
        x = m.pre_feedforward_layernorm(h).to(BF16)
        idxs, ws = [], []
        for s0 in range(0, n, sub):
            s1 = min(n, s0 + sub)
            _, w, idx = m.mlp.gate(x[s0:s1])
            idxs.append(idx)
            ws.append(w)
        idx, w = torch.cat(idxs), torch.cat(ws)
    routed = routed_experts(L, x, idx, w)
    with tm("shared"):
        for s0 in range(0, n, sub):
            s1 = min(n, s0 + sub)
            y = routed[s0:s1] + m.mlp.shared_experts(x[s0:s1])
            y = m.post_feedforward_layernorm(y.float())
            h[s0:s1] = m.feedforward_residual_gate(y, h[s0:s1])
        del routed, x
    return idx.to(torch.uint8).cpu().numpy(), w.to(torch.float16).cpu().numpy()


# ------------------------------------------------------------------------------------------ eval
@torch.no_grad()
def evaluate(pack: Path, state, rows, plans, sub: int = 2048):
    from transformers.models.ergo.modeling_ergo import ErgoRMSNorm

    top = pack / "top.safetensors"
    with safe_open(str(top), framework="pt", device=str(DEV)) as f:
        nw = f.get_tensor("norm.weight")
        head = reconstruct(
            f.get_tensor("output.trellis"),
            f.get_tensor("output.suh"),
            f.get_tensor("output.svh"),
            dtype=BF16,
            col_chunk=16384,
        )  # [H, V]
    norm = ErgoRMSNorm(HID, eps=1e-12).to(DEV)
    norm.weight.data = nw
    per_row = {}
    for plan in plans:
        h = state.read(plan["a"], plan["z"])
        for ri in plan["rows"]:
            r = rows[ri]
            o, n = r["offset"] - plan["a"], r["length"]
            tgt = torch.tensor(r["ids"][1:], device=DEV)
            nll = 0.0
            for s0 in range(0, n - 1, sub):
                s1 = min(n - 1, s0 + sub)
                hs = norm(h[o + s0 : o + s1]).to(BF16)
                logits = torch.mm(hs, head, out_dtype=torch.float32)
                nll += F.cross_entropy(logits, tgt[s0:s1], reduction="sum").item()
            per_row[r["id"]] = (nll, n - 1)
        del h
    dom = defaultdict(lambda: [0.0, 0])
    for r in rows:
        nll, cnt = per_row[r["id"]]
        dom[r["domain"]][0] += nll
        dom[r["domain"]][1] += cnt
    tot = [sum(v[0] for v in dom.values()), sum(v[1] for v in dom.values())]
    out = {
        d: {"tokens": c, "loss": s / c, "ppl": math.exp(s / c)} for d, (s, c) in sorted(dom.items())
    }
    out["_all"] = {"tokens": tot[1], "loss": tot[0] / tot[1], "ppl": math.exp(tot[0] / tot[1])}
    return out


# ------------------------------------------------------------------------------------------ counts
def write_counts(out: Path, rows, n_tokens: int, layers):
    dom_of_tok = np.empty(n_tokens, np.int32)
    doms = sorted({r["domain"] for r in rows})
    di = {d: i for i, d in enumerate(doms)}
    for r in rows:
        dom_of_tok[r["offset"] : r["offset"] + r["length"]] = di[r["domain"]]
    counts = np.zeros((len(doms), 63, N_EXP), np.int64)
    wsum = np.zeros((len(doms), 63, N_EXP), np.float64)
    for L in layers:
        if L < 1:
            continue
        ip, wp = out / "routes" / f"layer-{L:02d}.idx.npy", out / "routes" / f"layer-{L:02d}.w.npy"
        if not ip.exists():
            continue
        idx, w = np.load(ip).astype(np.int64), np.load(wp).astype(np.float64)
        flat = (dom_of_tok[:, None] * N_EXP + idx).ravel()
        counts[:, L - 1] = np.bincount(flat, minlength=len(doms) * N_EXP).reshape(len(doms), N_EXP)
        wsum[:, L - 1] = np.bincount(flat, weights=w.ravel(), minlength=len(doms) * N_EXP).reshape(
            len(doms), N_EXP
        )
    doc = {
        "schema": "ergo-desktop-route-counts-v1",
        "note": "layer index i in each [63][256] matrix is model layer i+1; counts = routes, weights = summed routing weight",
        "tokens_by_domain": {d: int((dom_of_tok == i).sum()) for d, i in di.items()},
        "counts_all": counts.sum(0).tolist(),
        "counts_by_domain": {d: counts[i].tolist() for d, i in di.items()},
        "weight_by_domain": {d: np.round(wsum[i], 4).tolist() for d, i in di.items()},
    }
    tmp = out / "route_counts.json.partial"
    tmp.write_text(json.dumps(doc), encoding="utf-8", newline="\n")
    os.replace(tmp, out / "route_counts.json")


# ------------------------------------------------------------------------------------------ main
