"""CSA / SWA sparse-MQA attention benchmark (DeepSeek-V4.1-Flash shapes).

Source model: DeepSeek-V4.1-Flash-1017 (DeepseekV41ForCausalLM). Attention is
CSA (Compressed Sparse Attention), not hy4-flash DSA:
  - compress_ratio==0 layers: pure SWA (window 128)
  - compress_ratio in {1,2}: index_topk=512 compressed positions plus the
    SWA window 128. combine_topk_swa_indices pads that to K=640.
  - 64 query heads, head_dim / V = 512

Prefill and decode are different production kernels. This bench:
  --phase prefill (default): one paged pool + block_ids, the post-gather BF16
    workspace that flash_mla_sparse_fwd sees. With paged FP8 input, wrappers
    dequantize that pool inside the timed call.
  --phase decode: two pools (SWA + compressed) and separate index tensors,
    plus a combined slot buffer for the math reference. GPU wrappers invoke
    flash_mla_with_kvcache with the two pools and their separate lengths.

topk_length is the scanned prefix (combine combined_lens / decode topk_length):
slots at index >= topk_length are padding and are ignored, even if not -1.
Holes inside the prefix stay -1. On the default kv_seqlen=16384 matrix the
prefix fills the buffer (CSA 640, SWA 128).

--dtype fp8 defaults to the FlashMLA V4 paged layout (584 B/token). V4.1
MXFP8 is 528 B/token. Uniform 512 B e4m3 is an explicit q8kv8/TRTLLM
requant-workspace opt-in.

Usage:
    python bench_dsv41_sparse_mla.py                      # CSA prefill, sink on
    python bench_dsv41_sparse_mla.py --mode swa --no-sink
    python bench_dsv41_sparse_mla.py --phase decode --q-lens 4 64
    python bench_dsv41_sparse_mla.py --impl my_mod:my_fn --csv csa.csv

Prefill signature (topk_length is passed only if the callable accepts it):
    fn(Q, kvcache, block_ids, topk_ids, sink_weight, block_size, *, topk_length=None)

Decode: accept keyword swa_kv (and the other pool/index tensors), or set
fn.SUPPORTS_DECODE = False to record pass=unsupported without running.
"""

import argparse
import csv
import importlib
import inspect
import math
import statistics
import sys
import time

import torch
import torch.nn.functional as F

QK_DIM = 512  # head_dim = nope 448 + rope 64
V_DIM = 512   # CSA/MQA: V uses full head_dim
INDEX_TOPK = 512   # compressed-KV sparse count (config.index_topk)
SWA_WINDOW = 128   # config.sliding_window
CSA_TOPK = INDEX_TOPK + SWA_WINDOW  # 640: combine width for 512+128 (already % 128 == 0)

DEFAULT_Q_LENS = [4, 8, 16, 32, 64, 128, 512, 1024, 4096, 8192, 16384, 32768]
DEFAULT_PAGE_SIZES = [64, 128, 256]
FP8_LAYOUT_BYTES = {"v4": 584, "v41": 528, "uniform": 512}
FP8_MAX = 448.0

# Decode / prefill batch-major tensors. KV pools are not in this set.
_BATCH_FIELDS = (
    "Q", "block_ids", "topk_ids", "topk_length",
    "swa_block_ids", "comp_block_ids",
    "swa_indices", "extra_indices", "swa_slots", "extra_slots",
    "swa_lens", "extra_lens",
)


class Inputs:
    """Tensors for one case. Missing decode fields stay None on the prefill path."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def slice_batch(self, n):
        out = Inputs()
        for key, value in self.__dict__.items():
            if key in _BATCH_FIELDS and torch.is_tensor(value):
                value = value[:n]
            setattr(out, key, value)
        return out


def quantize_ds_mla(x):
    """[..., 512] -> uint8 [..., 512] uniform e4m3 (nope 448 + rope 64)."""
    return x.float().clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(torch.uint8)


def dequantize_ds_mla(p):
    """uint8 [..., 512] -> float32 [..., 512]."""
    return p.contiguous().view(torch.float8_e4m3fn).float()


def _ue8m0_bytes(scales):
    """Encode positive power-of-two scales using UE8M0/E8M0 bit patterns."""
    dtype = getattr(torch, "float8_e8m0fnu", None)
    if dtype is not None:
        try:
            return scales.to(dtype).view(torch.uint8)
        except RuntimeError:
            pass
    # UE8M0 uses an exponent-only byte with bias 127. These scales are exact
    # powers of two, so this is bit-identical to the dtype cast.
    return (torch.log2(scales).round().to(torch.int32) + 127).clamp(0, 254).to(torch.uint8)


def _ue8m0_values(encoded):
    dtype = getattr(torch, "float8_e8m0fnu", None)
    if dtype is not None:
        try:
            return encoded.contiguous().view(dtype).float()
        except RuntimeError:
            pass
    return torch.pow(2.0, encoded.to(torch.float32) - 127.0)


def _tile_scales(x, tile_size):
    amax = x.float().abs().reshape(*x.shape[:-1], -1, tile_size).amax(dim=-1)
    inv = (amax / FP8_MAX).clamp_min(1e-4)
    return torch.pow(2.0, torch.ceil(torch.log2(inv)))


def quantize_paged_kv(kv, layout="v4"):
    """BF16 [blocks,page,(1,)512] -> FlashMLA paged uint8 layout."""
    if layout not in ("v4", "v41"):
        raise ValueError(f"paged layout must be v4 or v41, got {layout}")
    if kv.ndim == 4:
        if kv.shape[-2] != 1:
            raise ValueError(f"expected one KV head, got shape {tuple(kv.shape)}")
        kv = kv.squeeze(-2)
    if kv.ndim != 3 or kv.shape[-1] != QK_DIM:
        raise ValueError(f"expected [blocks,page,512], got {tuple(kv.shape)}")
    nb, page, _ = kv.shape
    bytes_per_token = FP8_LAYOUT_BYTES[layout]
    data_bytes = 576 if layout == "v4" else 512
    scale_bytes = 8 if layout == "v4" else 16
    flat = torch.empty((nb, page * bytes_per_token), dtype=torch.uint8, device=kv.device)
    data = flat[:, :page * data_bytes].view(nb, page, data_bytes)
    scale_rows = flat[:, page * data_bytes:].view(nb, page, scale_bytes)

    if layout == "v4":
        scales = _tile_scales(kv[..., :448], 64)
        quant = kv[..., :448].float() / scales.repeat_interleave(64, dim=-1)
        data[..., :448] = quant.clamp(-FP8_MAX, FP8_MAX).to(
            torch.float8_e4m3fn).view(torch.uint8)
        data[..., 448:] = kv[..., 448:].contiguous().view(torch.uint8)
        scale_rows.zero_()
        scale_rows[..., :7] = _ue8m0_bytes(scales)
    else:
        scales = _tile_scales(kv, 32)
        quant = kv.float() / scales.repeat_interleave(32, dim=-1)
        data.copy_(quant.clamp(-FP8_MAX, FP8_MAX).to(
            torch.float8_e4m3fn).view(torch.uint8))
        scale_rows.copy_(_ue8m0_bytes(scales))
    return flat.view(torch.float8_e4m3fn).view(nb, page, 1, bytes_per_token)


def dequantize_paged_kv(cache):
    """FlashMLA V4/V41 paged bytes -> BF16 [blocks,page,1,512]."""
    if cache.ndim != 4 or cache.shape[-2] != 1:
        raise ValueError(f"expected [blocks,page,1,bytes], got {tuple(cache.shape)}")
    layout_bytes = cache.shape[-1]
    if layout_bytes not in (584, 528):
        raise ValueError(f"unsupported paged FP8 bytes/token: {layout_bytes}")
    nb, page = cache.shape[:2]
    flat = cache.contiguous().view(torch.uint8).view(nb, -1)
    if layout_bytes == 584:
        data = flat[:, :page * 576].view(nb, page, 576)
        scale_rows = flat[:, page * 576:].view(nb, page, 8)
        q = data[..., :448].contiguous().view(torch.float8_e4m3fn).float()
        scales = _ue8m0_values(scale_rows[..., :7]).repeat_interleave(64, dim=-1)
        out = torch.empty((nb, page, QK_DIM), dtype=torch.bfloat16, device=cache.device)
        out[..., :448] = q * scales
        out[..., 448:] = data[..., 448:].contiguous().view(torch.bfloat16)
    else:
        data = flat[:, :page * 512].view(nb, page, 512)
        scale_rows = flat[:, page * 512:].view(nb, page, 16)
        q = data.contiguous().view(torch.float8_e4m3fn).float()
        scales = _ue8m0_values(scale_rows).repeat_interleave(32, dim=-1)
        out = (q * scales).to(torch.bfloat16)
    return out.view(nb, page, 1, QK_DIM)


def dequantize_kv(kv):
    """Decode any benchmark KV representation to BF16."""
    if kv.dtype not in (torch.uint8, torch.float8_e4m3fn):
        return kv
    if kv.shape[-1] in (584, 528):
        return dequantize_paged_kv(kv)
    if kv.shape[-1] == 512:
        return dequantize_ds_mla(kv).to(torch.bfloat16)
    raise ValueError(f"unknown KV layout with last dim {kv.shape[-1]}")


def ensure_flashmla_fp8(kv, layout="v4"):
    """Return FlashMLA paged FP8, auto-converting BF16/uniform input."""
    if kv.dtype in (torch.uint8, torch.float8_e4m3fn) and kv.shape[-1] in (584, 528):
        return kv
    return quantize_paged_kv(dequantize_kv(kv), layout)


def _softmax_with_sink(P, sink_logit, *, dim=-1):
    combined = torch.cat([P, sink_logit.expand(*P.shape[:-1], 1)], dim=dim)
    w = F.softmax(combined, dim=dim)
    return w.narrow(dim, 0, P.size(dim))


def _col_valid(ids, length, max_id):
    """True where the index is inside the scanned prefix and in range.

    `length` is topk_length: columns >= length are padding (ignored). -1 holes
    inside the prefix are also invalid. `length` None keeps the -1 / OOB mask.
    """
    valid = (ids >= 0) & (ids < max_id)
    if length is None:
        return valid
    cols = torch.arange(ids.shape[-1], device=ids.device)
    if length.ndim == 0:
        return valid & (cols < length)
    return valid & (cols < length.unsqueeze(-1))


def _flat_kv(kv):
    if kv.dtype in (torch.uint8, torch.float8_e4m3fn):
        return dequantize_kv(kv).reshape(-1, QK_DIM).float()
    return kv.reshape(-1, QK_DIM)


def _q_chunk(Q, s, e):
    if Q.dtype == torch.uint8:
        return dequantize_ds_mla(Q[s:e])
    return Q[s:e].float()


def _attend(q, K, valid, sink_weight):
    """q [B,H,D] float, K [B,K,D] float, valid [B,K] -> bf16 [B,H,V]."""
    P = torch.einsum("bhd,bkd->bhk", q, K) / math.sqrt(QK_DIM)
    P = P.masked_fill(~valid.unsqueeze(1), float("-inf"))
    if sink_weight is None:
        w = F.softmax(P, dim=-1)
    else:
        w = _softmax_with_sink(P, sink_weight.float().view(1, q.shape[1], 1), dim=-1)
    return torch.einsum("bhk,bkd->bhd", w, K[..., :V_DIM]).to(torch.bfloat16)


def _logical_to_slots(block_ids, logical, page_size):
    """Logical positions -> paged slots. -1 stays -1."""
    t = logical.clamp(min=0).long()
    page = torch.gather(block_ids.long(), 1, t // page_size)
    slot = (page * page_size + (t % page_size)).to(torch.int32)
    return torch.where(logical < 0, torch.full_like(logical, -1), slot)


def naive_sparse_mla(Q, kvcache, block_ids, topk_ids, sink_weight=None, block_size=64,
                     topk_length=None):
    """Reference: one query token per loop iteration. Prefill / single pool."""
    num_batch, num_head_q = Q.shape[0], Q.shape[1]
    flat = _flat_kv(kvcache)
    out = torch.empty(num_batch, num_head_q, V_DIM, dtype=torch.bfloat16, device=Q.device)
    max_kv = flat.shape[0]
    for b in range(num_batch):
        topk = topk_ids[b]
        length = None if topk_length is None else topk_length[b]
        valid = _col_valid(topk, length, max_kv)
        idx = topk.clamp(min=0)
        page = block_ids[b, idx // block_size]
        rows = (page * block_size + (idx % block_size)).clamp(max=max_kv - 1)
        K = flat[rows].float().unsqueeze(0)
        q = _q_chunk(Q, b, b + 1)
        out[b] = _attend(q, K, valid.unsqueeze(0), sink_weight)[0]
    return out


def ref_sparse_mla(Q, kvcache=None, block_ids=None, topk_ids=None, sink_weight=None,
                   block_size=64, chunk=256, topk_length=None, *,
                   swa_kv=None, comp_kv=None, swa_slots=None, extra_slots=None,
                   swa_lens=None, extra_lens=None, **_unused):
    """Vectorized reference.

    Prefill: pass the single pool positionally (post-gather workspace).
    Decode: pass swa_kv (and comp_kv for CSA). topk_ids are combined slots into
    cat(comp_flat, swa_flat); naive_decode gathers the two pools separately so
    the two paths cross-check.
    """
    if swa_kv is not None:
        return _ref_decode(Q, swa_kv, comp_kv, topk_ids, topk_length, sink_weight, chunk)
    return _ref_prefill(Q, kvcache, block_ids, topk_ids, sink_weight, block_size,
                        chunk, topk_length)


def _ref_prefill(Q, kvcache, block_ids, topk_ids, sink_weight, block_size, chunk,
                 topk_length):
    num_batch, num_head_q = Q.shape[0], Q.shape[1]
    flat = _flat_kv(kvcache)
    out = torch.empty(num_batch, num_head_q, V_DIM, dtype=torch.bfloat16, device=Q.device)
    max_kv = flat.shape[0]
    for s in range(0, num_batch, chunk):
        e = min(s + chunk, num_batch)
        topk = topk_ids[s:e]
        length = None if topk_length is None else topk_length[s:e]
        valid = _col_valid(topk, length, max_kv)
        idx = topk.clamp(min=0)
        page = torch.gather(block_ids[s:e], 1, idx // block_size)
        rows = (page * block_size + (idx % block_size)).clamp(max=max_kv - 1)
        K = flat[rows].float()
        out[s:e] = _attend(_q_chunk(Q, s, e), K, valid, sink_weight)
    return out


def _ref_decode(Q, swa_kv, comp_kv, combined_slots, topk_length, sink_weight, chunk):
    """One softmax over combined slots into cat(compressed flat, SWA flat)."""
    swa_flat = _flat_kv(swa_kv)
    if comp_kv is None:
        flat, slots = swa_flat, combined_slots
    else:
        comp_flat = _flat_kv(comp_kv)
        flat = torch.cat([comp_flat, swa_flat], dim=0)
        slots = combined_slots
    num_batch, num_head_q = Q.shape[0], Q.shape[1]
    out = torch.empty(num_batch, num_head_q, V_DIM, dtype=torch.bfloat16, device=Q.device)
    for s in range(0, num_batch, chunk):
        e = min(s + chunk, num_batch)
        length = None if topk_length is None else topk_length[s:e]
        K, valid = _gather_k(flat, slots[s:e], length)
        out[s:e] = _attend(_q_chunk(Q, s, e), K, valid, sink_weight)
    return out


def _gather_k(flat, slots, length):
    n = flat.shape[0]
    valid = _col_valid(slots, length, n)
    idx = slots.clamp(min=0, max=n - 1).long()
    return flat[idx].float(), valid


def naive_decode_sparse_mla(Q, swa_kv, comp_kv, swa_slots, extra_slots, swa_lens,
                            extra_lens, sink_weight=None):
    """Decode reference: gather each pool, then one softmax. Sparse rows first."""
    num_batch, num_head_q = Q.shape[0], Q.shape[1]
    swa_flat = _flat_kv(swa_kv)
    comp_flat = None if comp_kv is None else _flat_kv(comp_kv)
    out = torch.empty(num_batch, num_head_q, V_DIM, dtype=torch.bfloat16, device=Q.device)
    for b in range(num_batch):
        parts_k, parts_v = [], []
        if comp_flat is not None:
            K, valid = _gather_k(comp_flat, extra_slots[b:b + 1], extra_lens[b:b + 1])
            parts_k.append(K)
            parts_v.append(valid)
        K, valid = _gather_k(swa_flat, swa_slots[b:b + 1], swa_lens[b:b + 1])
        parts_k.append(K)
        parts_v.append(valid)
        out[b] = _attend(_q_chunk(Q, b, b + 1), torch.cat(parts_k, dim=1),
                         torch.cat(parts_v, dim=1), sink_weight)[0]
    return out


def _alloc_paged(num_batch, kv_seqlen, page_size, device):
    assert kv_seqlen % page_size == 0, "kv_seqlen must be a multiple of page_size"
    num_blocks_total = kv_seqlen // page_size
    max_blocks = max(num_blocks_total * 2, 1)
    kv = torch.randn(max_blocks, page_size, QK_DIM, dtype=torch.bfloat16,
                     device=device) / math.sqrt(QK_DIM)
    block_ids = torch.empty(num_batch, num_blocks_total, dtype=torch.int32, device=device)
    for s in range(0, num_batch, 4096):
        e = min(s + 4096, num_batch)
        block_ids[s:e] = torch.rand(e - s, max_blocks, device=device).argsort(dim=1)[:, :num_blocks_total]
    return kv, block_ids


def _sparse_ids(num_batch, count, kv_seqlen, invalid_frac, device):
    sparse = torch.randint(0, kv_seqlen, (num_batch, count), dtype=torch.int32, device=device)
    if invalid_frac > 0:
        mask = torch.rand(sparse.shape, device=device) < invalid_frac
        sparse = torch.where(mask, torch.full_like(sparse, -1), sparse)
    return sparse


def _window_ids(num_batch, kv_seqlen, window, device):
    pos = torch.arange(kv_seqlen - window, kv_seqlen, dtype=torch.int32, device=device)
    return pos.unsqueeze(0).expand(num_batch, window).contiguous()


def make_inputs(num_batch, kv_seqlen, topk, num_heads, page_size, device, mode="csa",
                invalid_frac=0.0, seed=41, dtype="bf16",
                index_topk=INDEX_TOPK, swa_window=SWA_WINDOW, fp8_layout="v4"):
    """Prefill inputs: one query per batch, one paged pool (post-gather workspace).

    Returns Q, kvcache, block_ids, topk_ids, sink, topk_length.
    topk_length is the scanned prefix. Default long context fills the buffer
    (CSA: index_topk + window, SWA: topk). Pure SWA never plants -1; CSA
    compressed ids only get -1 when invalid_frac>0 (default 0).
    """
    torch.manual_seed(seed)
    kvcache, block_ids = _alloc_paged(num_batch, kv_seqlen, page_size, device)
    Q = torch.randn(num_batch, num_heads, QK_DIM, dtype=torch.bfloat16,
                    device=device) / math.sqrt(QK_DIM)
    if mode == "swa":
        topk_ids = _window_ids(num_batch, kv_seqlen, topk, device)
        topk_length = torch.full((num_batch,), topk, dtype=torch.int32, device=device)
    elif mode == "csa":
        assert topk == index_topk + swa_window, (
            f"CSA topk must be index_topk+swa_window={index_topk + swa_window}, got {topk}")
        assert kv_seqlen >= swa_window, "kv_seqlen must cover the SWA window"
        sparse = _sparse_ids(num_batch, index_topk, kv_seqlen, invalid_frac, device)
        window = _window_ids(num_batch, kv_seqlen, swa_window, device)
        topk_ids = torch.cat([sparse, window], dim=1)
        # combine_topk_swa_indices: prefix = topk_len + swa_len. Full context
        # uses the whole 512+128; internal -1s are holes, not the tail.
        topk_length = torch.full((num_batch,), topk, dtype=torch.int32, device=device)
    else:
        raise ValueError(f"unknown mode {mode}")
    sink = torch.randn(num_heads, dtype=torch.float32, device=device)
    if dtype == "fp8":
        if fp8_layout == "uniform":
            Q, kvcache = quantize_ds_mla(Q), quantize_ds_mla(kvcache)
        else:
            kvcache = quantize_paged_kv(kvcache, fp8_layout)
    return Q, kvcache, block_ids, topk_ids, sink, topk_length


def make_decode_inputs(num_batch, kv_seqlen, topk, num_heads, page_size, device, mode="csa",
                       invalid_frac=0.0, seed=41, dtype="bf16",
                       index_topk=INDEX_TOPK, swa_window=SWA_WINDOW, fp8_layout="v4"):
    """Two paged pools and separate index tensors, plus combined slots.

    SWA pool and (CSA only) compressed pool are independent paged caches. BF16
    mode uses 512 values/token; FP8 mode defaults to V4 584 B/token and can
    select V41 528 B/token or explicit uniform 512 B workspace. Each pool has
    its own page table. Indices:
      swa_indices / swa_slots: window positions (logical / paged slots), length 128
      extra_indices / extra_slots: compressed logical / slots, length 512
        (optional -1 holes only if invalid_frac>0)
      topk_ids: slots into cat(comp_flat, swa_flat), sparse half then SWA half
      topk_length: extra_len + swa_len (the scanned prefix, not a compacted
        non-(-1) count)

    Pool length is kv_seqlen for both caches. Production compressed length is
    about kv_seqlen / compress_ratio; that scale is not applied here.
    """
    torch.manual_seed(seed)
    Q = torch.randn(num_batch, num_heads, QK_DIM, dtype=torch.bfloat16,
                    device=device) / math.sqrt(QK_DIM)
    swa_kv, swa_block_ids = _alloc_paged(num_batch, kv_seqlen, page_size, device)
    assert kv_seqlen >= swa_window, "kv_seqlen must cover the SWA window"
    swa_indices = _window_ids(num_batch, kv_seqlen, swa_window, device)
    swa_lens = torch.full((num_batch,), swa_window, dtype=torch.int32, device=device)
    swa_slots = _logical_to_slots(swa_block_ids, swa_indices, page_size)

    comp_kv = comp_block_ids = extra_indices = extra_slots = extra_lens = None
    if mode == "swa":
        topk_ids = swa_slots
        topk_length = swa_lens
        assert topk == swa_window, f"SWA topk must be {swa_window}, got {topk}"
    elif mode == "csa":
        assert topk == index_topk + swa_window, (
            f"CSA topk must be {index_topk + swa_window}, got {topk}")
        comp_kv, comp_block_ids = _alloc_paged(num_batch, kv_seqlen, page_size, device)
        extra_indices = _sparse_ids(num_batch, index_topk, kv_seqlen, invalid_frac, device)
        extra_lens = torch.full((num_batch,), index_topk, dtype=torch.int32, device=device)
        extra_slots = _logical_to_slots(comp_block_ids, extra_indices, page_size)
        offset = comp_kv.shape[0] * page_size
        swa_part = torch.where(swa_indices < 0, torch.full_like(swa_slots, -1),
                               swa_slots + offset)
        topk_ids = torch.cat([extra_slots, swa_part.to(torch.int32)], dim=1)
        topk_length = extra_lens + swa_lens
    else:
        raise ValueError(f"unknown mode {mode}")

    sink = torch.randn(num_heads, dtype=torch.float32, device=device)
    if dtype == "fp8":
        if fp8_layout == "uniform":
            Q = quantize_ds_mla(Q)
            swa_kv = quantize_ds_mla(swa_kv)
            if comp_kv is not None:
                comp_kv = quantize_ds_mla(comp_kv)
        else:
            # flash_mla_with_kvcache takes BF16 Q with paged FP8 caches.
            swa_kv = quantize_paged_kv(swa_kv, fp8_layout)
            if comp_kv is not None:
                comp_kv = quantize_paged_kv(comp_kv, fp8_layout)
    return Inputs(
        Q=Q, sink=sink, page_size=page_size, topk=topk,
        swa_kv=swa_kv, swa_block_ids=swa_block_ids,
        swa_indices=swa_indices, swa_slots=swa_slots, swa_lens=swa_lens,
        comp_kv=comp_kv, comp_block_ids=comp_block_ids,
        extra_indices=extra_indices, extra_slots=extra_slots, extra_lens=extra_lens,
        topk_ids=topk_ids, topk_length=topk_length,
        kvcache=None, block_ids=None,
    )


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
    a, b = out.float().flatten(), ref.float().flatten()
    cos = F.cosine_similarity(a, b, dim=0).item()
    rel = ((a - b).norm() / b.norm()).item()
    return cos, rel


def load_impl(spec):
    if spec == "ref":
        return ref_sparse_mla
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def _signature(fn):
    try:
        return inspect.signature(fn)
    except (TypeError, ValueError):
        return None


def _accepts(fn, name):
    sig = _signature(fn)
    if sig is None:
        return False
    if name in sig.parameters:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _filter_kwargs(fn, payload):
    sig = _signature(fn)
    if sig is None:
        return {}
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return payload
    return {k: v for k, v in payload.items() if k in sig.parameters}


def bind_sparse_fwd_kwargs(op, sink_weight, topk_length, *, sink_requires_length=False):
    """Forward attn_sink / topk_length only when `op` accepts them.

    Production parity needs both. If sink is set and the op cannot take it,
    raise — do not time a sink-less kernel and call it a match.
    """
    sig = _signature(op)
    params = {} if sig is None else sig.parameters
    var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    def ok(name):
        return var_kw or name in params

    kw = {}
    if sink_weight is not None:
        if not ok("attn_sink"):
            raise NotImplementedError(
                "installed sparse op has no attn_sink; production parity requires it")
        kw["attn_sink"] = sink_weight
    if topk_length is not None and ok("topk_length"):
        kw["topk_length"] = topk_length
    if sink_weight is not None and sink_requires_length and "topk_length" not in kw:
        raise NotImplementedError(
            "this op requires topk_length together with attn_sink")
    return kw


def supports_decode(fn):
    flag = getattr(fn, "SUPPORTS_DECODE", None)
    if flag is not None:
        return bool(flag)
    return _accepts(fn, "swa_kv")


def invoke(fn, phase, inp):
    if phase == "prefill":
        kwargs = {}
        if _accepts(fn, "topk_length"):
            kwargs["topk_length"] = inp.topk_length
        return fn(inp.Q, inp.kvcache, inp.block_ids, inp.topk_ids, inp.sink,
                  inp.page_size, **kwargs)
    if not _accepts(fn, "swa_kv"):
        raise NotImplementedError(
            "decode needs swa_kv (dual cache); this callable is prefill-only")
    payload = dict(
        Q=inp.Q,
        kvcache=inp.kvcache,
        block_ids=inp.block_ids,
        topk_ids=inp.topk_ids,
        sink_weight=inp.sink,
        block_size=inp.page_size,
        topk_length=inp.topk_length,
        swa_kv=inp.swa_kv,
        comp_kv=inp.comp_kv,
        swa_block_ids=inp.swa_block_ids,
        comp_block_ids=inp.comp_block_ids,
        swa_indices=inp.swa_indices,
        extra_indices=inp.extra_indices,
        swa_slots=inp.swa_slots,
        extra_slots=inp.extra_slots,
        swa_lens=inp.swa_lens,
        extra_lens=inp.extra_lens,
    )
    return fn(**_filter_kwargs(fn, payload))


def _case_id(mode, phase, page_size, q_len):
    q_tag = f"{q_len // 1024}K" if q_len >= 1024 else str(q_len)
    if phase == "decode":
        return f"{mode.upper()}-D-P{page_size}-q{q_tag}"
    return f"{mode.upper()}-P{page_size}-q{q_tag}"


def _length_cell(topk_length, fallback):
    if topk_length is None:
        return str(fallback)
    lo = int(topk_length.min())
    hi = int(topk_length.max())
    return str(lo) if lo == hi else "mixed"


def check_alignment_cpu():
    """CPU checks: topk_length masks the tail; decode dual-pool matches combined slots."""
    device = "cpu"
    Q, kv, block_ids, topk_ids, sink, topk_length = make_inputs(
        2, 256, CSA_TOPK, 4, 64, device, mode="csa")
    length = torch.full_like(topk_length, 10)
    ids_real = topk_ids.clone()
    ids_real[:, 10] = 3
    logical = 3
    page = int(block_ids[0, logical // 64])
    kv = kv.clone()
    kv[page, logical % 64] = 50
    ids_pad = ids_real.clone()
    ids_pad[:, 10] = -1
    masked = ref_sparse_mla(Q, kv, block_ids, ids_real, sink, 64, topk_length=length)
    masked_pad = ref_sparse_mla(Q, kv, block_ids, ids_pad, sink, 64, topk_length=length)
    if not torch.equal(masked, masked_pad):
        raise AssertionError("topk_length did not drop the column past the prefix")
    naive = naive_sparse_mla(Q, kv, block_ids, ids_real, sink, 64, topk_length=length)
    cos, rel = accuracy(masked, naive)
    if cos < 0.999 or rel > 0.02:
        raise AssertionError(f"prefill naive/ref diverged cos={cos} rel={rel}")
    open_real = ref_sparse_mla(Q, kv, block_ids, ids_real, sink, 64, topk_length=None)
    open_pad = ref_sparse_mla(Q, kv, block_ids, ids_pad, sink, 64, topk_length=None)
    if torch.equal(open_real, open_pad):
        raise AssertionError("control column did not change the output; mask check is vacuous")

    for mode in ("csa", "swa"):
        topk = CSA_TOPK if mode == "csa" else SWA_WINDOW
        inp = make_decode_inputs(2, 256, topk, 4, 64, device, mode=mode)
        got = ref_sparse_mla(
            inp.Q, swa_kv=inp.swa_kv, comp_kv=inp.comp_kv, topk_ids=inp.topk_ids,
            topk_length=inp.topk_length, sink_weight=inp.sink, swa_slots=inp.swa_slots,
            extra_slots=inp.extra_slots, swa_lens=inp.swa_lens, extra_lens=inp.extra_lens)
        exp = naive_decode_sparse_mla(
            inp.Q, inp.swa_kv, inp.comp_kv, inp.swa_slots, inp.extra_slots,
            inp.swa_lens, inp.extra_lens, inp.sink)
        cos, rel = accuracy(got, exp)
        if cos < 0.999 or rel > 0.02:
            raise AssertionError(f"decode {mode} naive/ref diverged cos={cos} rel={rel}")
    for layout, size in (("v4", 584), ("v41", 528)):
        x = torch.randn(2, 64, QK_DIM, dtype=torch.bfloat16) / math.sqrt(QK_DIM)
        packed = quantize_paged_kv(x, layout)
        if packed.shape != (2, 64, 1, size):
            raise AssertionError(f"{layout} shape mismatch: {tuple(packed.shape)}")
        unpacked = dequantize_paged_kv(packed).squeeze(2)
        cos, rel = accuracy(unpacked, x)
        if cos < 0.999 or rel > 0.05:
            raise AssertionError(f"{layout} quant roundtrip diverged cos={cos} rel={rel}")
        inp = make_decode_inputs(
            2, 256, CSA_TOPK, 4, 64, device, mode="csa",
            dtype="fp8", fp8_layout=layout)
        got = ref_sparse_mla(
            inp.Q, swa_kv=inp.swa_kv, comp_kv=inp.comp_kv,
            topk_ids=inp.topk_ids, topk_length=inp.topk_length,
            sink_weight=inp.sink)
        exp = naive_decode_sparse_mla(
            inp.Q, inp.swa_kv, inp.comp_kv, inp.swa_slots, inp.extra_slots,
            inp.swa_lens, inp.extra_lens, inp.sink)
        cos, rel = accuracy(got, exp)
        if cos < 0.999 or rel > 0.05:
            raise AssertionError(f"decode {layout} naive/ref diverged cos={cos} rel={rel}")
    return "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--impl", default="ref", help="'ref' or module:function of the kernel under test")
    ap.add_argument("--phase", choices=["prefill", "decode"], default="prefill",
                    help="prefill: single-pool post-gather workspace; decode: two KV pools")
    ap.add_argument("--mode", choices=["csa", "swa"], default="csa",
                    help="csa: compressed top-512 + SWA 128 (K=640); swa: window only")
    ap.add_argument("--q-lens", type=int, nargs="+", default=DEFAULT_Q_LENS)
    ap.add_argument("--page-sizes", type=int, nargs="+", default=DEFAULT_PAGE_SIZES)
    ap.add_argument("--kv-seqlen", type=int, default=16384)
    ap.add_argument("--topk", type=int, help="indices per query (default: 640 csa, 128 swa)")
    ap.add_argument("--num-heads", type=int, default=64, help="query heads (default: 64)")
    ap.add_argument("--dtype", choices=["bf16", "fp8"], default="bf16",
                    help="bf16, or FP8 using --fp8-layout (default: V4 584 B)")
    ap.add_argument("--fp8-layout", choices=["v4", "v41", "uniform"], default="v4",
                    help="FP8 bytes/token: v4=584 (H20/SM90 default), "
                         "v41=528 (MXFP8), uniform=512 (q8kv8/TRTLLM workspace)")
    ap.add_argument("--sink", dest="sink", action="store_true", default=True,
                    help="pass sink_weight [h_q] (default: on)")
    ap.add_argument("--no-sink", dest="sink", action="store_false",
                    help="disable attention sink")
    ap.add_argument("--invalid-frac", type=float, default=0.0,
                    help="fraction of CSA compressed topk ids set to -1 "
                         "(holes inside the prefix; default 0; SWA ignores this)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--check-rows", type=int, default=256,
                    help="query rows checked against the naive reference (0 = skip)")
    ap.add_argument("--min-cos", type=float, default=0.999)
    ap.add_argument("--max-rel-err", type=float,
                    help="default 0.02 for bf16, 0.05 for fp8")
    ap.add_argument("--csv", help="write results to this CSV file")
    args = ap.parse_args()
    if args.topk is None:
        args.topk = CSA_TOPK if args.mode == "csa" else SWA_WINDOW
    if args.max_rel_err is None:
        # Sparse FlashMLA decode always consumes FP8 caches; BF16 decode input
        # is auto-quantized by aligned wrappers and therefore uses FP8 tolerance.
        args.max_rel_err = 0.05 if args.dtype == "fp8" or args.phase == "decode" else 0.02

    fn = load_impl(args.impl)
    decode_ready = args.phase == "prefill" or supports_decode(fn)
    if args.phase == "decode" and not decode_ready:
        print("note: impl does not run decode dual-cache; rows are pass=unsupported",
              file=sys.stderr)
    kv_bytes_per_token = (
        QK_DIM * 2 if args.dtype == "bf16" else FP8_LAYOUT_BYTES[args.fp8_layout])
    header = ["case", "phase", "q_len", "kv_seqlen", "num_heads", "topk", "page_size",
              "has_sink", "topk_length", "latency_us", "TFLOPS", "GB/s",
              "cos_vs_ref", "rel_err", "pass"]
    print(",".join(header))
    results = []
    has_sink = "1" if args.sink else "0"
    for page_size in args.page_sizes:
        for q_len in args.q_lens:
            case = _case_id(args.mode, args.phase, page_size, q_len)
            if not decode_ready:
                row = [case, args.phase, q_len, args.kv_seqlen, args.num_heads, args.topk,
                       page_size, has_sink, args.topk, "", "", "", "", "", "unsupported"]
                print(",".join(map(str, row)), flush=True)
                results.append(row)
                continue

            if args.phase == "prefill":
                Q, kvcache, block_ids, topk_ids, sink, topk_length = make_inputs(
                    q_len, args.kv_seqlen, args.topk, args.num_heads, page_size, args.device,
                    args.mode, args.invalid_frac, dtype=args.dtype,
                    fp8_layout=args.fp8_layout)
                inp = Inputs(Q=Q, kvcache=kvcache, block_ids=block_ids, topk_ids=topk_ids,
                             sink=sink if args.sink else None, page_size=page_size,
                             topk_length=topk_length)
            else:
                inp = make_decode_inputs(
                    q_len, args.kv_seqlen, args.topk, args.num_heads, page_size, args.device,
                    args.mode, args.invalid_frac, dtype=args.dtype,
                    fp8_layout=args.fp8_layout)
                inp.sink = inp.sink if args.sink else None

            length_cell = _length_cell(inp.topk_length, args.topk)

            def run(fn=fn, inp=inp):
                return invoke(fn, args.phase, inp)

            try:
                cos, rel, ok = float("nan"), float("nan"), "unchecked"
                if args.check_rows:
                    n = min(args.check_rows, q_len)
                    out = run()[:n]
                    if args.phase == "prefill":
                        ref = naive_sparse_mla(
                            inp.Q[:n], inp.kvcache, inp.block_ids[:n], inp.topk_ids[:n],
                            inp.sink, page_size, topk_length=inp.topk_length[:n])
                    else:
                        ref = naive_decode_sparse_mla(
                            inp.Q[:n], inp.swa_kv, inp.comp_kv,
                            inp.swa_slots[:n],
                            None if inp.extra_slots is None else inp.extra_slots[:n],
                            inp.swa_lens[:n],
                            None if inp.extra_lens is None else inp.extra_lens[:n],
                            inp.sink)
                    cos, rel = accuracy(out, ref)
                    ok = "yes" if cos >= args.min_cos and rel <= args.max_rel_err else "NO"
                lat = time_kernel(run, (), args.device, args.warmup, args.iters)
            except NotImplementedError:
                row = [case, args.phase, q_len, args.kv_seqlen, args.num_heads, args.topk,
                       page_size, has_sink, length_cell, "", "", "", "", "", "unsupported"]
                print(",".join(map(str, row)), flush=True)
                results.append(row)
                continue

            # Actual compute: valid slots only (-1 holes and past topk_length excluded).
            topk_ids = inp.topk_ids
            valid = topk_ids >= 0
            if inp.topk_length is not None:
                col = torch.arange(topk_ids.shape[1], device=topk_ids.device)
                valid = valid & (col.unsqueeze(0) < inp.topk_length.unsqueeze(1))
            valid_slots = int(valid.sum().item())
            flops = 2 * valid_slots * args.num_heads * (QK_DIM + V_DIM)
            gather_bytes = valid_slots * kv_bytes_per_token
            row = [case, args.phase, q_len, args.kv_seqlen, args.num_heads, args.topk,
                   page_size, has_sink, length_cell,
                   f"{lat:.2f}", f"{flops / lat / 1e6:.2f}", f"{gather_bytes / lat / 1e3:.1f}",
                   f"{cos:.5f}", f"{rel:.4f}", ok]
            print(",".join(map(str, row)), flush=True)
            results.append(row)

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(results)


if __name__ == "__main__":
    main()
