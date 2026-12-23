"""Official DeepEP (deep_ep.Buffer) factory for bench_hy4_ep --impl."""
from __future__ import annotations

import os

import torch
import torch.distributed as dist
from deep_ep import Buffer


def _dequant_fp8(x, scale):
    """x [..., H] float8, scale [..., H/128] -> bf16."""
    if scale is None:
        return x
    return (x.float().unflatten(-1, (-1, 128)) * scale.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


class DeepEP:
    """Wrap deep_ep.Buffer to match RefEP dispatch/combine signature."""

    def __init__(self, group, num_experts, hidden, mode, max_tokens_per_rank):
        self.group = group
        self.mode = mode
        self.hidden = hidden
        self.num_experts = num_experts
        self.world = dist.get_world_size(group)
        self.E = num_experts // self.world
        self.max_tokens = int(max_tokens_per_rank)
        self.rank = dist.get_rank(group)

        nvl = int(os.environ.get("DEEPEP_NVL_BYTES", 256 * 1024 * 1024))
        if mode == "normal":
            self.buf = Buffer(
                group,
                num_nvl_bytes=nvl,
                num_rdma_bytes=0,
                low_latency_mode=False,
                num_qps_per_rank=1,
                explicitly_destroy=True,
            )
        else:
            need = 2 * (self.max_tokens + 1)
            cur = int(os.environ.get("NVSHMEM_QP_DEPTH", "1024"))
            if cur < need:
                os.environ["NVSHMEM_QP_DEPTH"] = str(1 << (need - 1).bit_length())
            rdma = Buffer.get_low_latency_rdma_size_hint(
                self.max_tokens, hidden, self.world, num_experts
            )
            self.buf = Buffer(
                group,
                num_nvl_bytes=nvl,
                num_rdma_bytes=rdma,
                low_latency_mode=True,
                num_qps_per_rank=self.E,
                allow_nvlink_for_low_latency_mode=True,
                explicitly_destroy=True,
            )

    def __del__(self):
        try:
            self.buf.destroy()
        except Exception:
            pass

    def dispatch(self, x, x_scale, topk_idx, topk_weights):
        topk_idx = topk_idx.to(torch.int64)
        topk_weights = topk_weights.to(torch.float32)

        if self.mode == "normal":
            (
                num_tokens_per_rank,
                num_tokens_per_rdma_rank,
                num_tokens_per_expert,
                is_token_in_rank,
                _event,
            ) = self.buf.get_dispatch_layout(
                topk_idx=topk_idx,
                num_experts=self.num_experts,
                async_finish=False,
                allocate_on_comm_stream=False,
            )
            x_arg = x if x_scale is None else (x, x_scale)
            (
                recv_x,
                recv_topk_idx,
                recv_topk_weights,
                num_list,
                handle,
                _event,
            ) = self.buf.dispatch(
                x=x_arg,
                handle=None,
                num_tokens_per_rank=num_tokens_per_rank,
                num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
                is_token_in_rank=is_token_in_rank,
                num_tokens_per_expert=num_tokens_per_expert,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                expert_alignment=1,
                config=Buffer.get_dispatch_config(self.world),
                async_finish=False,
                allocate_on_comm_stream=False,
            )
            if isinstance(recv_x, tuple):
                rx, rs = recv_x
            else:
                rx, rs = recv_x, None
            recv_count = torch.tensor(num_list, dtype=torch.int32, device=x.device)
            return rx, rs, recv_topk_idx, recv_topk_weights, recv_count, handle

        # LL: bf16 bit-exact (use_fp8=False). fp8: DeepEP LL has no pre-quant
        # pass-through — official path is BF16 + use_fp8 + round_scale (pow2).
        if x.dtype == torch.float8_e4m3fn:
            x_ll = _dequant_fp8(x, x_scale)
            use_fp8, round_scale = True, True
        else:
            x_ll = x
            use_fp8, round_scale = False, False

        packed, recv_count, handle, _event, _hook = self.buf.low_latency_dispatch(
            x_ll,
            topk_idx,
            self.max_tokens,
            self.num_experts,
            use_fp8=use_fp8,
            round_scale=round_scale,
            use_ue8m0=False,
            async_finish=False,
            return_recv_hook=False,
        )
        if use_fp8:
            rx, rs = packed
        else:
            rx, rs = packed, None
        handle = (handle, topk_idx, topk_weights)
        return rx, rs, None, None, recv_count.to(torch.int32), handle

    def combine(self, y, handle):
        if self.mode == "normal":
            out, _recv_w, _event = self.buf.combine(
                x=y,
                handle=handle,
                topk_weights=None,
                config=Buffer.get_combine_config(self.world),
                async_finish=False,
                allocate_on_comm_stream=False,
            )
            return out

        deepep_handle, topk_idx, topk_weights = handle
        out, _event, _hook = self.buf.low_latency_combine(
            y,
            topk_idx,
            topk_weights,
            deepep_handle,
            use_logfmt=False,
            async_finish=False,
            return_recv_hook=False,
        )
        return out


def make_ep(group, num_experts, hidden, mode, max_tokens_per_rank):
    return DeepEP(group, num_experts, hidden, mode, max_tokens_per_rank)
