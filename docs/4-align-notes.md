# CSA bench alignment notes

Status after the decode/FP8-layout alignment pass. Case 1–3 (MoE) are unchanged.

## ALIGNED

- Shapes and math: `h_q=64`, QK=V=512, scale `1/sqrt(512)`, CSA K=640 (512+128), pure SWA 128.
- Docs no longer say prefill and decode share one kernel. `--phase {prefill,decode}` defaults to prefill.
- Prefill keeps the single-pool `block_ids` gather. It is the post-gather BF16 workspace (`flash_mla_sparse_fwd`), not the two production pools.
- `topk_length` is the scanned prefix (`combine_topk_swa_indices` combined_lens): columns past it are ignored; `-1` holes inside it stay. The reference masks with it. Impls receive it when their signature accepts it.
- `--sink` is on by default (`--no-sink` disables). Production parity needs `attn_sink` and `topk_length`.
- Decode builder: separate SWA and compressed pools, separate logical ids and paged slots (window 128 + sparse 512), and combined slots into `cat(comp_flat, swa_flat)` with `topk_length`. The reference checks the two gathers against the combined buffer.
- BF16 wrappers pass `attn_sink` and `topk_length` when the installed op accepts them. `q8kv8` no longer rejects sink. `Q8KV8_CONV` defaults to `each` (requant is inside the timed call). `Q8KV8_CONV=cached` is opt-in and not an alignment run.
- FP8 byte layouts are documented: SM90 V4 584 B, SM100 MXFP8 528 B, uniform 512 B only for TRTLLM-gen / the requant workspace.
- `--dtype fp8` now defaults to V4 584 B/token on H20/SM90. `--fp8-layout v41`
  selects MXFP8 528 B/token; `uniform` is the explicit 512 B q8kv8/TRTLLM
  workspace opt-in. V4/V41 quantization uses block-level data rows followed by
  scale rows and is dequantized correctly by the references and prefill wrappers.
- The FlashMLA and BF16 wrappers run decode through `flash_mla_with_kvcache`:
  BF16 Q, FP8 SWA `k_cache`, optional compressed `extra_k_cache`, separate
  paged indices and lengths, `attn_sink`, `head_dim_v=512`, and
  `is_fp8_kvcache=True`. BF16/uniform decode pools are converted to V4 in the
  timed wrapper call. Their `SUPPORTS_DECODE` flag is now true.

## Remaining gaps

- Compressed NVFP4 288 B/token remains out of scope. Both decode pools use
  V4/V41 FP8 in this bench.
- Prefill page tables are still one random table per query token. Production gathers per request once (`dequantize_and_gather_k_cache`) and the sparse kernel sees workspace indices. The wrapper's `block_ids` gather stays inside the timed prefill call.
- Default `kv_seqlen=16384` fills the prefix, so `topk_length == topk`. The tail-pad mask is implemented and CPU-checked, but the default matrix does not shorten the prefix. Compressed pool length is `kv_seqlen`, not `kv_seqlen / compress_ratio`.
- Lightning indexer, compressor, and post-attention inverse RoPE stay out of scope.
