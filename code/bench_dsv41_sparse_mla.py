"""DSA / SWA sparse-MLA attention benchmark (dsv4.1-flash shapes).

Source model: DeepSeek-V4.1-Flash-1017 (DeepseekV41ForCausalLM).
Every layer has a sliding window (128); layers with compress_ratio>0 also gather
index_topk=512 compressed KV positions. Both modes use 64 query heads.

Each query token gathers its own top-k KV rows from a paged latent KV cache,
computes softmax(Q·Kᵀ/sqrt(512)) with an optional attention sink, and returns
the weighted sum of the first 448 nope dims (V).

Default DSA matrix: q_len 4..32K, kv_seqlen 16384, topk 512, 64 query heads,
page_size 64/128/256. q_len is num_batch: one query token per batch, each batch
its own sequence with its own page table (as in the business `_build_inputs`).
SWA uses the same kernel with the last 128 positions as indices, also 64 heads.
FLOPs and bytes count all topk slots, including the invalid (-1) ones.

Usage:
    python bench_dsv41_sparse_mla.py                      # full DSA matrix, torch reference
    python bench_dsv41_sparse_mla.py --mode swa           # SWA matrix (window 128, 64 heads)
    python bench_dsv41_sparse_mla.py --impl my_mod:my_fn  # benchmark a vendor kernel
    python bench_dsv41_sparse_mla.py --dtype fp8 --impl my_mod:my_fn  # FP8 Q + FP8 KV
    python bench_dsv41_sparse_mla.py --q-lens 4 64 --page-sizes 64 --csv out.csv

A vendor kernel must have the same signature and output as `ref_sparse_mla`:
    fn(Q, kvcache, block_ids, topk_ids, sink_weight, block_size) -> out

--dtype bf16 (default): Q [num_batch, h_q, 512] and kvcache [blocks, page_size, 512]
are BF16. --dtype fp8: Q and KV are both FP8 in the 512-byte uniform e4m3 layout
(448 nope + 64 rope, DeepSeekV4UniformFP8KVPool); out stays BF16 [num_batch, h_q, 448].
The fp8 reference runs on the dequantized inputs, so the check measures the kernel itself.
"""

import argparse
import csv
import importlib
import math
import statistics
import time

import torch
import torch.nn.functional as F

QK_DIM = 512  # nope 448 + rope 64 (DeepSeek-V4.1 head_dim)
V_DIM = 448   # V == nope dims (first 448 of K)

DEFAULT_Q_LENS = [4, 8, 16, 32, 64, 128, 512, 1024, 4096, 8192, 16384, 32768]
DEFAULT_PAGE_SIZES = [64, 128, 256]
FP8_BYTES = 512  # uniform FP8: 448 e4m3 nope + 64 e4m3 rope (DeepSeekV4UniformFP8KVPool)
FP8_MAX = 448.0


def quantize_ds_mla(x):
    """[..., 512] -> uint8 [..., 512] uniform e4m3 (nope 448 + rope 64).

    Matches DeepSeekV4UniformFP8KVPool: contiguous e4m3, scales supplied outside
    the cache. For the bench we bake a single global scale of 1 into the values
    (inputs are already N(0,1)/sqrt(512) so they fit e4m3).
    """
    return x.float().clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(torch.uint8)


def dequantize_ds_mla(p):
    """uint8 [..., 512] -> float32 [..., 512]."""
    return p.contiguous().view(torch.float8_e4m3fn).float()


def _softmax_with_sink(P, sink_logit, *, dim=-1):
    combined = torch.cat([P, sink_logit.expand(*P.shape[:-1], 1)], dim=dim)
    w = F.softmax(combined, dim=dim)
    return w.narrow(dim, 0, P.size(dim))


def naive_sparse_mla(Q, kvcache, block_ids, topk_ids, sink_weight=None, block_size=64):
    """Reference from the business spec: one query token per loop iteration."""
    num_batch, num_head_q = Q.shape[0], Q.shape[1]
    if Q.dtype == torch.uint8:
        Q, kvcache = dequantize_ds_mla(Q), dequantize_ds_mla(kvcache)
    out = torch.zeros(num_batch, num_head_q, V_DIM, dtype=torch.float32, device=Q.device)
    max_kv = kvcache.shape[0] * block_size
    for b in range(num_batch):
        topk = topk_ids[b]
        valid = (topk >= 0) & (topk < max_kv)
        idx = topk.clamp(min=0)
        page = block_ids[b, idx // block_size]
        rows = page * block_size + (idx % block_size)
        K = kvcache.reshape(-1, QK_DIM)[rows].float()
        V = K[:, :V_DIM]
        P = Q[b].float() @ K.t() / math.sqrt(QK_DIM)
        P = P.masked_fill(~valid.unsqueeze(0), float("-inf"))
        if sink_weight is None:
            w = F.softmax(P, dim=-1)
        else:
            w = _softmax_with_sink(P, sink_weight.float().view(num_head_q, 1), dim=-1)
        out[b] = w @ V
    return out.to(torch.bfloat16)


def ref_sparse_mla(Q, kvcache, block_ids, topk_ids, sink_weight=None, block_size=64,
                   chunk=256):
    """Same math as `naive_sparse_mla`, vectorized over chunks of query tokens."""
    num_batch, num_head_q = Q.shape[0], Q.shape[1]
    fp8 = Q.dtype == torch.uint8
    out = torch.empty(num_batch, num_head_q, V_DIM, dtype=torch.bfloat16, device=Q.device)
    max_kv = kvcache.shape[0] * block_size
    flat = dequantize_ds_mla(kvcache.reshape(-1, FP8_BYTES)) if fp8 else kvcache.reshape(-1, QK_DIM)
    for s in range(0, num_batch, chunk):
        e = min(s + chunk, num_batch)
        topk = topk_ids[s:e]
        valid = (topk >= 0) & (topk < max_kv)
        idx = topk.clamp(min=0)
        page = torch.gather(block_ids[s:e], 1, idx // block_size)
        rows = page * block_size + (idx % block_size)
        K = flat[rows].float()                                    # [c, topk, 512]
        q = dequantize_ds_mla(Q[s:e]) if fp8 else Q[s:e].float()
        P = torch.einsum("chd,ckd->chk", q, K) / math.sqrt(QK_DIM)
        P = P.masked_fill(~valid.unsqueeze(1), float("-inf"))
        if sink_weight is None:
            w = F.softmax(P, dim=-1)
        else:
            w = _softmax_with_sink(P, sink_weight.float().view(1, num_head_q, 1), dim=-1)
        out[s:e] = torch.einsum("chk,ckd->chd", w, K[..., :V_DIM]).to(torch.bfloat16)
    return out


def make_inputs(num_batch, kv_seqlen, topk, num_heads, page_size, device, mode="dsa",
                invalid_frac=0.1, seed=41, dtype="bf16"):
    """Inputs as in the business harness `_build_inputs`: one query token per batch,
    each batch its own sequence of kv_seqlen tokens with its own random page table.

    The physical pool holds 2x the pages one sequence needs; each batch maps its
    kv_seqlen/page_size logical pages to a random subset of that pool.
    dsa: topk_ids = randint(0, kv_seqlen) (repeats allowed), invalid_frac of them -1.
    swa: topk_ids = the last `topk` positions of the sequence (sliding window).
    dtype="fp8": Q and kvcache are the BF16 tensors quantized with `quantize_ds_mla`.
    """
    assert kv_seqlen % page_size == 0, "kv_seqlen must be a multiple of page_size"
    torch.manual_seed(seed)
    num_blocks_total = kv_seqlen // page_size
    max_blocks = max(num_blocks_total * 2, 1)
    kvcache = torch.randn(max_blocks, page_size, QK_DIM, dtype=torch.bfloat16,
                          device=device) / math.sqrt(QK_DIM)
    # Per-batch random page table, vectorized randperm(max_blocks)[:num_blocks_total].
    block_ids = torch.empty(num_batch, num_blocks_total, dtype=torch.int32, device=device)
    for s in range(0, num_batch, 4096):
        e = min(s + 4096, num_batch)
        block_ids[s:e] = torch.rand(e - s, max_blocks, device=device).argsort(dim=1)[:, :num_blocks_total]
    Q = torch.randn(num_batch, num_heads, QK_DIM, dtype=torch.bfloat16,
                    device=device) / math.sqrt(QK_DIM)
    if mode == "swa":
        window = torch.arange(kv_seqlen - topk, kv_seqlen, dtype=torch.int32, device=device)
        topk_ids = window.unsqueeze(0).expand(num_batch, topk).contiguous()
    else:
        topk_ids = torch.randint(0, kv_seqlen, (num_batch, topk), dtype=torch.int32, device=device)
        if invalid_frac > 0:
            mask = torch.rand(topk_ids.shape, device=device) < invalid_frac
            topk_ids = torch.where(mask, torch.full_like(topk_ids, -1), topk_ids)
    sink = torch.randn(num_heads, dtype=torch.float32, device=device)
    if dtype == "fp8":
        Q, kvcache = quantize_ds_mla(Q), quantize_ds_mla(kvcache)
    return Q, kvcache, block_ids, topk_ids, sink


def _sync(device):
    kind = torch.device(device).type
    if kind != "cpu":
        getattr(torch, kind).synchronize()


def time_kernel(fn, args, device, warmup, iters, flush_mb=256):
    """Median wall time in µs of `fn(*args)`, flushing L2 before every run."""
    flush = torch.empty(flush_mb * 1024 * 1024, dtype=torch.uint8, device=device)
    for _ in range(warmup):
        fn(*args)
    _sync(device)
    times = []
    for _ in range(iters):
        flush.zero_()
        _sync(device)
        t0 = time.perf_counter()
        fn(*args)
        _sync(device)
        times.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(times)


def accuracy(out, ref):
    """Cosine similarity and relative L2 error; cosine alone misses a uniform
    scale error such as a dropped sink."""
    a, b = out.float().flatten(), ref.float().flatten()
    cos = F.cosine_similarity(a, b, dim=0).item()
    rel = ((a - b).norm() / b.norm()).item()
    return cos, rel


def load_impl(spec):
    if spec == "ref":
        return ref_sparse_mla
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--impl", default="ref", help="'ref' or module:function of the kernel under test")
    ap.add_argument("--mode", choices=["dsa", "swa"], default="dsa",
                    help="dsa: random top-k indices; swa: sliding-window indices")
    ap.add_argument("--q-lens", type=int, nargs="+", default=DEFAULT_Q_LENS)
    ap.add_argument("--page-sizes", type=int, nargs="+", default=DEFAULT_PAGE_SIZES)
    ap.add_argument("--kv-seqlen", type=int, default=16384)
    ap.add_argument("--topk", type=int, help="indices per query (default: 512 dsa index_topk, 128 swa window)")
    ap.add_argument("--num-heads", type=int, help="query heads (default: 64 for both DSA and SWA)")
    ap.add_argument("--dtype", choices=["bf16", "fp8"], default="bf16",
                    help="bf16: BF16 Q and KV; fp8: Q and KV both FP8 (512-byte uniform e4m3 layout)")
    ap.add_argument("--sink", action="store_true", help="pass a random sink_weight [h_q]")
    ap.add_argument("--invalid-frac", type=float, default=0.1,
                    help="fraction of DSA topk_ids set to -1 (invalid)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--check-rows", type=int, default=256,
                    help="query rows checked against naive_sparse_mla (0 = skip)")
    ap.add_argument("--min-cos", type=float, default=0.999)
    ap.add_argument("--max-rel-err", type=float,
                    help="default 0.02 for bf16, 0.05 for fp8 (allows FP8 softmax probabilities)")
    ap.add_argument("--csv", help="write results to this CSV file")
    args = ap.parse_args()
    if args.topk is None:
        args.topk = 512 if args.mode == "dsa" else 128
    if args.num_heads is None:
        args.num_heads = 64  # dsv4.1-flash: same head count for DSA and SWA
    if args.max_rel_err is None:
        args.max_rel_err = 0.02 if args.dtype == "bf16" else 0.05

    fn = load_impl(args.impl)
    kv_bytes_per_token = QK_DIM * 2 if args.dtype == "bf16" else FP8_BYTES
    header = ["case", "q_len", "kv_seqlen", "num_heads", "topk", "page_size",
              "latency_us", "TFLOPS", "GB/s", "cos_vs_ref", "rel_err", "pass"]
    print(",".join(header))
    results = []
    for page_size in args.page_sizes:
        for q_len in args.q_lens:
            q_tag = f"{q_len // 1024}K" if q_len >= 1024 else str(q_len)
            case = f"{args.mode.upper()}-P{page_size}-q{q_tag}"
            Q, kvcache, block_ids, topk_ids, sink = make_inputs(
                q_len, args.kv_seqlen, args.topk, args.num_heads, page_size, args.device,
                args.mode, args.invalid_frac, dtype=args.dtype)
            sink = sink if args.sink else None
            call = (Q, kvcache, block_ids, topk_ids, sink, page_size)

            cos, rel, ok = float("nan"), float("nan"), "unchecked"
            if args.check_rows:
                n = min(args.check_rows, q_len)
                out = fn(*call)[:n]
                ref = naive_sparse_mla(Q[:n], kvcache, block_ids[:n], topk_ids[:n], sink, page_size)
                cos, rel = accuracy(out, ref)
                ok = "yes" if cos >= args.min_cos and rel <= args.max_rel_err else "NO"

            lat = time_kernel(fn, call, args.device, args.warmup, args.iters)
            flops = 2 * q_len * args.num_heads * args.topk * (QK_DIM + V_DIM)
            gather_bytes = q_len * args.topk * kv_bytes_per_token
            row = [case, q_len, args.kv_seqlen, args.num_heads, args.topk, page_size,
                   f"{lat:.2f}", f"{flops / lat / 1e6:.2f}", f"{gather_bytes / lat / 1e3:.1f}",
                   f"{cos:.5f}", f"{rel:.4f}", ok]
            print(",".join(map(str, row)), flush=True)
            results.append(row)
            del Q, kvcache, block_ids, topk_ids, sink

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(results)


if __name__ == "__main__":
    main()
