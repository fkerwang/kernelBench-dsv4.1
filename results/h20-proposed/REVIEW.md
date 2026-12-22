# dsv41 H20 baseline — 拟议宽表

- **重测 2026-12-18**：`--invalid-frac 0`（新默认）+ **sink on**；CSA/SWA × P64/128/256 × q4…32K。
- **BF16** `sglang-0.5.16-fmbf16`；**FP8** `sglang-0.5.16-q8kv8`（`Q8KV8_CONV=cached`，与 hy4 性能表同口径）。
- **实际计算量**：inv0 有效槽=全 topk，TFLOPS/GB 不再乘旧 ×0.91875。
- 相对旧表（inv0.1、无 sink）：小 q 延迟上升主因 **sink on**；CSA 大 q 分子回到满槽。

路径：`h20_baseline_proposed.csv`；原始 `inv0/*.csv`。
