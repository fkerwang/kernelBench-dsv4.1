"""SGLang q8kv8 sparse prefill for DSv4.1 CSA.

FlashMLA V4 (584 B) and V41 (528 B) paged caches are dequantized inside the
timed call before q8kv8's per-tensor requant. Uniform 512 B remains available
as the explicit TRTLLM/q8kv8 workspace layout. Decode is unsupported here.
"""
import math
import os

import torch
from sglang.jit_kernel.sparse_mla_q8kv8_prefill_sm90 import (
    sparse_mla_q8kv8_prefill_fwd,
)

from bench_dsv41_sparse_mla import (
    bind_sparse_fwd_kwargs,
    dequantize_ds_mla,
    dequantize_kv,
)

SM_SCALE = 1.0 / math.sqrt(512)
CONV = os.environ.get("Q8KV8_CONV", "each")
_cache = {}


def _per_tensor_fp8(x):
    scale = (x.abs().amax() / 448.0).clamp_min(1e-12).float().reshape(1)
    return (x / scale).to(torch.float8_e4m3fn), scale


def _convert(Q, kvcache, topk):
    h = Q.shape[1]
    qf = dequantize_ds_mla(Q) if Q.dtype == torch.uint8 else Q.float()
    q, q_scale = _per_tensor_fp8(qf)
    if h % 64:
        qp = q.new_zeros(q.shape[0], 64, q.shape[-1])
        qp[:, :h] = q
        q = qp
    kv_f = dequantize_kv(kvcache).reshape(-1, 512).float()
    kv8, kv_scale = _per_tensor_fp8(kv_f)
    kv = kv8.new_zeros(kv8.shape[0] + topk, 1, kv8.shape[-1])
    kv[:kv8.shape[0], 0] = kv8
    return q, q_scale, kv, kv_scale


def q8kv8_sparse(Q, kvcache=None, block_ids=None, topk_ids=None,
                 sink_weight=None, block_size=64, topk_length=None, *,
                 swa_kv=None, **_unused):
    if swa_kv is not None:
        raise NotImplementedError("q8kv8 prefill kernel has no dual-cache decode")
    if kvcache is None or block_ids is None or topk_ids is None:
        raise TypeError("prefill requires Q, kvcache, block_ids, topk_ids")
    if kvcache.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise AssertionError("q8kv8 requires --dtype fp8")
    h, topk = Q.shape[1], topk_ids.shape[1]
    key = (Q.data_ptr(), kvcache.data_ptr(), tuple(Q.shape), tuple(kvcache.shape), topk)
    if CONV == "each" or key not in _cache:
        if CONV != "each":
            _cache.clear()
        conv = _convert(Q, kvcache, topk)
        if CONV != "each":
            _cache[key] = conv
    else:
        conv = _cache[key]
    q, q_scale, kv, kv_scale = conv
    t = topk_ids.clamp_min(0).long()
    slot = torch.gather(block_ids.long(), 1, t // block_size) * block_size + t % block_size
    idx = torch.where(topk_ids < 0, -1, slot).to(torch.int32).unsqueeze(1)
    if h % 64 and sink_weight is not None:
        sink_weight = torch.cat(
            [sink_weight, sink_weight.new_full((64 - h,), float("-inf"))])
    if sink_weight is not None:
        sink_weight = sink_weight.float().contiguous()
    if topk_length is not None:
        topk_length = topk_length.to(torch.int32).contiguous()
    kw = bind_sparse_fwd_kwargs(
        sparse_mla_q8kv8_prefill_fwd, sink_weight, topk_length,
        sink_requires_length=True)
    out, _, _ = sparse_mla_q8kv8_prefill_fwd(
        q, kv, idx, SM_SCALE, q_scale, kv_scale, 512, **kw)
    return out[:, :h]


q8kv8_sparse.SUPPORTS_DECODE = False
