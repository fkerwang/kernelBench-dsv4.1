"""DeepGEMM grouped GEMM for bench_*_grouped_gemm --impl (bf16 / fp8).

dsv41 fp8 weights use 32x32 block scales; DeepGEMM m_grouped_fp8 expects
128x128. We requantize 32->128 once per weight tensor (single-entry cache)
so warmup/iters share the converted weights without leaking GPU memory.
"""
from __future__ import annotations

import sys

import torch

sys.path.insert(0, "/usr/local/lib/python3.14/dist-packages/vllm/third_party")
import deep_gemm  # noqa: E402

_fp8_w_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _to_fp8_128(w: torch.Tensor, w_scale: torch.Tensor):
    """Ensure weight scales are [E, N/128, K/128] for DeepGEMM."""
    E, N, K = w.shape
    if w_scale.shape[-2] == N // 128 and w_scale.shape[-1] == K // 128:
        return w, w_scale
    key = (id(w), id(w_scale), tuple(w.shape), tuple(w_scale.shape))
    hit = _fp8_w_cache.get(key)
    if hit is not None:
        return hit
    _fp8_w_cache.clear()  # only keep one converted weight set
    if w_scale.shape[-2] == N // 32 and w_scale.shape[-1] == K // 32:
        s = w_scale.repeat_interleave(32, -2).repeat_interleave(32, -1)
    else:
        raise ValueError(f"unsupported w_scale shape {tuple(w_scale.shape)} for w {tuple(w.shape)}")
    wb = (w.float() * s).to(torch.bfloat16)
    qs, ss = [], []
    for e in range(E):
        q, sc = deep_gemm.per_block_cast_to_fp8(wb[e], use_ue8m0=True, gran_k=128)
        qs.append(q)
        ss.append(sc)
    del wb
    out = (torch.stack(qs), torch.stack(ss))
    _fp8_w_cache[key] = out
    return out


def dg_grouped(x, x_scale, w, w_scale, layout):
    """Official DeepGEMM M-grouped GEMM (contiguous or masked)."""
    E, N, _K = w.shape
    is_fp8 = x.dtype == torch.float8_e4m3fn

    if is_fp8:
        if x_scale is None or w_scale is None:
            raise ValueError("fp8 requires scales")
        w, w_scale = _to_fp8_128(w, w_scale)
        a, b = (x, x_scale), (w, w_scale)
    else:
        if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
            raise ValueError(f"expected bf16 or fp8, got x={x.dtype} w={w.dtype}")
        a, b = x, w

    if layout.kind == "contiguous":
        out = torch.empty(x.shape[0], N, dtype=torch.bfloat16, device=x.device)
        if is_fp8:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(a, b, out, layout.m_indices)
        else:
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a, b, out, layout.m_indices)
        return out

    if layout.kind == "masked":
        max_m = int(x.shape[1])
        out = torch.empty(E, max_m, N, dtype=torch.bfloat16, device=x.device)
        if is_fp8:
            deep_gemm.m_grouped_fp8_gemm_nt_masked(a, b, out, layout.m_sizes, expected_m=max_m)
        else:
            deep_gemm.m_grouped_bf16_gemm_nt_masked(a, b, out, layout.m_sizes, expected_m=max_m)
        return out

    raise ValueError(f"unknown layout {layout.kind}")
