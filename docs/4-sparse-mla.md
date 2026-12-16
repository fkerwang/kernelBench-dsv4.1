# 4. CSA / SWA sparse MQA

> 参考代码：[code/bench_dsv41_sparse_mla.py](../code/bench_dsv41_sparse_mla.py)（仅供参考，口径以本文为准）

> **来源模型：DeepSeek-V4.1-Flash-1017（DeepseekV41ForCausalLM）。注意力是 CSA（Compressed Sparse Attention），不是 hy4-flash 的 DSA。**  
> - `compress_ratio == 0` 的层：纯 SWA（窗口 128）  
> - `compress_ratio ∈ {1,2}` 的层：**一次 kernel** 同时看压缩 KV 的 `index_topk=512` + 本层 SWA 128 → **K=640**  
> - 64 个 query 头，`head_dim` / V = 512；prefill 与 decode 同一 kernel，只差 query token 数

下表取自 `config.json` / `text_config`。kv_seqlen 16384 与 page_size 由业务给定。

<table>
  <colgroup><col width="260"/><col width="280"/><col width="200"/></colgroup>
  <thead><tr><th>config.json 字段</th><th>DeepSeek-V4.1-Flash-1017</th><th>本测例取值</th></tr></thead>
  <tbody><tr><td>architectures</td><td>DeepseekV41ForCausalLM</td><td>—</td></tr><tr><td>hidden_size</td><td>5120</td><td>不影响本 kernel</td></tr><tr><td>compress_ratios</td><td>0（纯 SWA）/ 1 / 2（CSA）</td><td>CSA 与 SWA 两种 mode</td></tr><tr><td>num_attention_heads</td><td>64</td><td>64</td></tr><tr><td>index_topk</td><td>512</td><td>CSA 中压缩段 512</td></tr><tr><td>sliding_window</td><td>128</td><td>SWA 128；CSA 末尾再拼 128</td></tr><tr><td>head_dim</td><td>512（nope 448 + rope 64）</td><td>QK 512，V 512</td></tr></tbody>
</table>

生产路径（vLLM / deepklox 实测）：CSA 层 indices 长度为 **640**（512 稀疏 + 128 窗口），`d_v=512`。

## 4.1 运行环境与测试命令

环境：Python 3 + PyTorch，单卡；默认 cuda，其他设备用 `--device`。

<table>
  <colgroup><col width="110"/><col width="280"/><col width="250"/><col width="160"/></colgroup>
  <thead><tr><th>测试矩阵</th><th>配置</th><th>命令</th><th>备注</th></tr></thead>
  <tbody><tr><td>CSA 全矩阵</td><td>query len 4…32K × page_size 64/128/256<br>kv_seqlen 16384，topk <b>640</b>，64 头</td><td>python bench_dsv41_sparse_mla.py --impl 模块名:函数名 --csv csa.csv</td><td>36 用例，ID 如 CSA-P64-q4K</td></tr><tr><td>SWA 全矩阵</td><td>同上 × page_size；窗口 128，64 头</td><td>python bench_dsv41_sparse_mla.py --mode swa --impl … --csv swa.csv</td><td>对应 compress_ratio=0 层</td></tr><tr><td>FP8（可选）</td><td>Q/KV 均 FP8（512 B uniform e4m3）</td><td>加 --dtype fp8</td><td>不支持填「不支持」</td></tr><tr><td>attention sink（可选）</td><td>sink_weight [h_q]</td><td>加 --sink</td><td>默认不传</td></tr></tbody>
</table>

## 4.2 算子签名与数据格式

```python
fn(Q, kvcache, block_ids, topk_ids, sink_weight, block_size) -> out  # BF16 [num_batch, h_q, 512]
```

<table>
  <colgroup><col width="120"/><col width="280"/><col width="340"/></colgroup>
  <thead><tr><th>参数</th><th>形状与类型（bf16）</th><th>说明</th></tr></thead>
  <tbody><tr><td>Q</td><td>BF16 [num_batch, h_q, 512]</td><td>每 batch 一个 query token</td></tr><tr><td>kvcache</td><td>BF16 [blocks, page_size, 512]</td><td>分页 latent；V = 全部 512 维</td></tr><tr><td>block_ids</td><td>int32 [num_batch, kv_seqlen/page_size]</td><td>页表</td></tr><tr><td>topk_ids</td><td>int32 [num_batch, topk]</td><td>CSA：前 512 压缩位 + 后 128 窗口；-1 无效（仅压缩段可无效）</td></tr><tr><td>sink_weight</td><td>float32 [h_q] 或 None</td><td>attention sink</td></tr><tr><td>block_size</td><td>int</td><td>page_size</td></tr></tbody>
</table>

FP8：uint8 […, 512] = 448 nope e4m3 + 64 rope e4m3（uniform）；输出仍 BF16 […, 512]。

## 4.3 内部计算逻辑与精度口径

| 步骤 | 操作 |
|---|---|
| ① 地址 | `row = block_ids[b, id//page] × page + id%page`；id&lt;0 无效 |
| ② Gather | gather topk 个 512 维 K；V = K |
| ③ QKᵀ | `/sqrt(512)`，无效位 -inf |
| ④ Softmax | 可选 sink 列 |
| ⑤ PV | → [h_q, 512] BF16 |

bf16：rel L2 ≤ 0.02；fp8：≤ 0.05。fn 内全部计时。

## 4.4 输入构建、通过条件、计时与输出列

| 项 | 说明 |
|---|---|
| 输入 | 每 batch 独立页表；Q/KV ~ N(0,1)/sqrt(512)。CSA：前 512 槽 randint + 10% 置 -1，后 128 槽为最后 128 位置。SWA：最后 128 全有效。 |
| 通过条件 | 前 256 batch vs naive；cos≥0.999 且 rel≤阈值 |
| 计时 | 预热 10、测 100 取中位；每次前刷 256MB L2；host 墙钟 |
| FLOPs/字节 | FLOPs = 2×B×h×topk×(512+512)；字节 = B×topk×(bf16 1024 B / fp8 512 B) |
| 输出列 | case、q_len、kv_seqlen、num_heads、topk、page_size、latency_us、TFLOPS、GB/s、cos_vs_ref、rel_err、pass |

## 4.5 与 hy4 DSA 的差别（勿混用）

| | hy4-flash DSA/SWA | DSv4.1 CSA |
|---|---|---|
| 名称 | DSA（全文 token top-k）/ SWA 分测 | **CSA**：压缩 KV top-k **与** SWA **同一次** attention |
| topk | DSA 2048 **或** SWA 512 | CSA **640**（512+128）或纯 SWA 128 |
| QK / V | 576 / 512 | **512 / 512** |
| KV 来源 | 每层自己的全文 latent | 压缩 KV 由 L2/8/14/20 生产并跨层复用；SWA 每层自有 |

图示（布局仅供参考）：

![sparse MLA 算子数据流](img/sparse-mla-dataflow.png)

![一层注意力示意](img/dsv41-attn-layer.png)

## 4.6 分页 KV cache

page_size 不改计算量，只影响 gather：CSA 压缩段索引分散；SWA 段连续。
