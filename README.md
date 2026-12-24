# kernelBench-dsv4.1

MoE 层测试规范（第 1–3 篇）与注意力测试规范（第 4 篇），配置取自 **DeepSeek-V4.1-Flash-1017**（`DeepseekV41ForCausalLM`）的 `config.json`。

MoE：hidden 5120、384 个路由专家、top-6、moe_intermediate 2304；专家权重 FP4（`expert_dtype: fp4`）、激活 FP8 动态量化，权重 block 32×32（UE8M0 scale）。

注意力：**CSA**（Compressed Sparse Attention，不是 hy4 的 DSA）：MQA `head_dim`/V=512，64 头。两套 KV pool（压缩 + SWA）。压缩层 prefill 用 `combine_topk_swa_indices` 把 `index_topk` 512 与 SWA 128 合成 **K=640**，再走 `flash_mla_sparse_fwd`；decode 是另一条双 cache kernel（`flash_mla_with_kvcache`）。纯 SWA 层只看窗口 128。生产对齐要带 `attn_sink` 和 `topk_length`。

<table>
  <colgroup><col width="160"/><col width="240"/><col width="340"/></colgroup>
  <thead><tr><th>文档</th><th>来源模型</th><th>关键配置（来自 config.json）</th></tr></thead>
  <tbody><tr><td>第 1–3 篇 MoE</td><td>DeepSeek-V4.1-Flash-1017</td><td>hidden 5120，384 专家 top-6，moe_intermediate 2304</td></tr><tr><td>第 4 篇 CSA / SWA</td><td>同上（text_config）</td><td>64 头；CSA topk 640（512+128）/ 纯 SWA 128；QK=V=512；prefill 与 decode 不同 kernel；sink + topk_length</td></tr></tbody>
</table>

原始 config 见 [cfg/DeepSeek-V4.1-Flash-1017.json](cfg/DeepSeek-V4.1-Flash-1017.json)。本仓库由 [kernelBench-hy4](https://github.com/fkerwang/kernelBench-hy4) 改配置生成。

## 目录

- [0. 总览](docs/0-overview.md)
  - [0.1 模型与测例对应](docs/0-overview.md#01-模型与测例对应)
  - [0.2 MoE 配置与测试范围（第 1–3 篇）](docs/0-overview.md#02-moe-配置与测试范围第-13-篇)
  - [0.3 注意力层与测试范围（第 4 篇）](docs/0-overview.md#03-注意力层与测试范围第-4-篇)
  - [0.4 profiler 补充列（ncu / msprof 更细粒度算子特征）](docs/0-overview.md#04-profiler-补充列ncu--msprof-更细粒度算子特征)
- [1. Grouped GEMM](docs/1-grouped-gemm.md)
- [2. DeepEP dispatch / combine](docs/2-deepep.md)
- [3. vLLM 融合 MoE 层](docs/3-vllm-moe.md)
- [4. CSA / SWA sparse MQA](docs/4-sparse-mla.md)
- [4 对齐笔记](docs/4-align-notes.md)

## 参考代码

[code/](code/) 下的脚本是各测例的参考实现，仅作备注参考；测试口径以上面的文档为准，可按自己的软件栈改写调用方式。

H20 官方 MoE 实测（5120/384/top6/2304）见 [results/h20-moe](results/h20-moe/)。
