# H20 MoE baselines — DeepSeek-V4.1 shapes (h141e140 EP8)

Config: hidden **5120**, experts **384**, top-**6**, moe_intermediate **2304** (FC1 N=4608).
Host `h141e140`, `dynam26122311-moeht`, deep_ep 2.1.0 + DeepGEMM.

## Kernels

| Case | Impl | Notes |
|------|------|-------|
| `gg_c_*` / `gg_m_*` bf16 | `deep_gemm` m_grouped_bf16 | official |
| `gg_c_*` / `gg_m_*` fp8 | DeepGEMM m_grouped_fp8 after **32×32→128×128** requant (`dg_impl.py`) | model SF is 32×32; DeepGEMM needs 128×128 |
| `ep_n_*` / `ep_ll_*` | `deep_ep.Buffer` via `deepep_impl.py` | official |
| tiny masked fp8 (m≈0–2) | some `pass=NO` | DeepGEMM masked edge; larger cases yes |

hy4 shapes (6144/256/top8/2048) live in [kernelBench-hy4/results/h20-moe](https://github.com/fkerwang/kernelBench-hy4/tree/main/results/h20-moe) — **not interchangeable**.
