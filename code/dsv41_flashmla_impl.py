"""vLLM sparse prefill plus FlashMLA FP8 dual-cache decode for DSv4.1 CSA."""
import math

import torch
from vllm.v1.attention.ops.flashmla import flash_mla_sparse_fwd

try:
    from vllm.v1.attention.ops.flashmla import (
        flash_mla_with_kvcache,
        get_mla_metadata,
    )
except ImportError:
    # Some vLLM releases only re-export sparse prefill.
    from flash_mla import flash_mla_with_kvcache, get_mla_metadata

from bench_dsv41_sparse_mla import (
    bind_sparse_fwd_kwargs,
    dequantize_ds_mla,
    dequantize_kv,
    ensure_flashmla_fp8,
)

SM_SCALE = 1.0 / math.sqrt(512)
_metadata = {}


def _bf16_q(q):
    if q.dtype == torch.uint8:
        q = dequantize_ds_mla(q)
    return q.to(torch.bfloat16).contiguous()


def _decode(Q, swa_kv, comp_kv, swa_slots, extra_slots, swa_lens, extra_lens,
            sink_weight):
    q = _bf16_q(Q).unsqueeze(1)
    swa_kv = ensure_flashmla_fp8(swa_kv)
    comp_kv = None if comp_kv is None else ensure_flashmla_fp8(comp_kv)
    indices = swa_slots.to(torch.int32).contiguous().unsqueeze(1)
    extra_indices = (
        None if extra_slots is None
        else extra_slots.to(torch.int32).contiguous().unsqueeze(1))
    topk_length = swa_lens.to(torch.int32).contiguous()
    extra_topk_length = (
        None if extra_lens is None else extra_lens.to(torch.int32).contiguous())
    if sink_weight is not None:
        sink_weight = sink_weight.float().contiguous()
    key = (
        tuple(q.shape), tuple(swa_kv.shape),
        None if comp_kv is None else tuple(comp_kv.shape),
        tuple(indices.shape),
        None if extra_indices is None else tuple(extra_indices.shape),
        topk_length.data_ptr(),
        None if extra_topk_length is None else extra_topk_length.data_ptr(),
    )
    if key not in _metadata:
        _metadata.clear()
        _metadata[key] = get_mla_metadata()[0]
    out, _ = flash_mla_with_kvcache(
        q=q,
        k_cache=swa_kv,
        block_table=None,
        cache_seqlens=None,
        head_dim_v=512,
        tile_scheduler_metadata=_metadata[key],
        num_splits=None,
        softmax_scale=SM_SCALE,
        causal=False,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=sink_weight,
        extra_k_cache=comp_kv,
        extra_indices_in_kvcache=extra_indices,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
    )
    return out[:, 0]


def flashmla_sparse(Q, kvcache=None, block_ids=None, topk_ids=None,
                    sink_weight=None, block_size=64, topk_length=None, *,
                    swa_kv=None, comp_kv=None, swa_slots=None, extra_slots=None,
                    swa_lens=None, extra_lens=None, **_unused):
    if swa_kv is not None:
        return _decode(
            Q, swa_kv, comp_kv, swa_slots, extra_slots, swa_lens, extra_lens,
            sink_weight)
    if kvcache is None or block_ids is None or topk_ids is None:
        raise TypeError("prefill requires Q, kvcache, block_ids, topk_ids")
    kv = dequantize_kv(kvcache)
    if kv.ndim == 4:
        kv = kv.squeeze(2)
    nb, ps, d = kv.shape
    assert d == 512, d
    kv = kv.reshape(nb * ps, 1, d)
    Q = _bf16_q(Q)
    t = topk_ids.clamp_min(0).long()
    slot = torch.gather(block_ids.long(), 1, t // block_size) * block_size + t % block_size
    idx = torch.where(topk_ids < 0, -1, slot).to(torch.int32).unsqueeze(1)
    h = Q.shape[1]
    if h % 64:
        q = Q.new_zeros(Q.shape[0], 64, d)
        q[:, :h] = Q
        Q = q
        if sink_weight is not None:
            sink_weight = torch.cat(
                [sink_weight, sink_weight.new_full((64 - h,), float("-inf"))])
    if sink_weight is not None:
        sink_weight = sink_weight.contiguous()
    if topk_length is not None:
        topk_length = topk_length.to(torch.int32).contiguous()
    kw = bind_sparse_fwd_kwargs(flash_mla_sparse_fwd, sink_weight, topk_length)
    out, _, _ = flash_mla_sparse_fwd(Q, kv, idx, SM_SCALE, 512, **kw)
    return out[:, :h]


flashmla_sparse.SUPPORTS_DECODE = True
