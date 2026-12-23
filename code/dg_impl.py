"""DeepGEMM grouped GEMM for bench_hy4_grouped_gemm --impl (bf16 / fp8)."""
from __future__ import annotations

import sys

import torch

sys.path.insert(0, "/usr/local/lib/python3.14/dist-packages/vllm/third_party")
import deep_gemm  # noqa: E402


def dg_grouped(x, x_scale, w, w_scale, layout):
    """Official DeepGEMM M-grouped GEMM (contiguous or masked).

    bf16: m_grouped_bf16_gemm_nt_{contiguous,masked}
    fp8:  m_grouped_fp8_gemm_nt_{contiguous,masked}
    """
    E, N, _K = w.shape
    is_fp8 = x.dtype == torch.float8_e4m3fn

    if is_fp8:
        if x_scale is None or w_scale is None:
            raise ValueError("fp8 requires scales")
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
