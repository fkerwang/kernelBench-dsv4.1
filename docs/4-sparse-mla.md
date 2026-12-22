# 4. CSA / SWA sparse MQA

> 参考代码：[code/bench_dsv41_sparse_mla.py](../code/bench_dsv41_sparse_mla.py)（仅供参考，口径以本文为准）

> **来源模型：DeepSeek-V4.1-Flash-1017（DeepseekV41ForCausalLM）。注意力是 CSA（Compressed Sparse Attention），不是 hy4-flash 的 DSA。**
> - `compress_ratio == 0` 的层：纯 SWA（窗口 128）
> - `compress_ratio ∈ {1,2}` 的层：indexer 的 `index_topk=512` 与本层 SWA 128 进同一次 attention，`combine_topk_swa_indices` 得到 **K=640**
> - 64 个 query 头，`head_dim` / V = 512
> - **prefill 与 decode 不是同一个 kernel**（见 4.7）。线上两条路径都要带 `attn_sink` 和 `topk_length`

下表取自 `config.json` / `text_config`。kv_seqlen 16384 与 page_size 由业务给定。

<table>
  <colgroup><col width="260"/><col width="280"/><col width="200"/></colgroup>
  <thead><tr><th>config.json 字段</th><th>DeepSeek-V4.1-Flash-1017</th><th>本测例取值</th></tr></thead>
  <tbody><tr><td>architectures</td><td>DeepseekV41ForCausalLM</td><td>—</td></tr><tr><td>hidden_size</td><td>5120</td><td>不影响本 kernel</td></tr><tr><td>compress_ratios</td><td>0（纯 SWA）/ 1 / 2（CSA）</td><td>CSA 与 SWA 两种 mode</td></tr><tr><td>num_attention_heads</td><td>64</td><td>64</td></tr><tr><td>index_topk</td><td>512</td><td>CSA 压缩段 512</td></tr><tr><td>sliding_window</td><td>128</td><td>SWA 128；CSA 再拼 128</td></tr><tr><td>head_dim</td><td>512（nope 448 + rope 64）</td><td>QK 512，V 512</td></tr></tbody>
</table>

生产路径（vLLM / SGLang）：两套分页 KV（本层 SWA + 压缩 KV，压缩 KV 由 kv_source 层生产并跨层复用）。CSA prefill 把两套 cache dequant 并 gather 成一块 BF16 workspace，`combine_topk_swa_indices` 写出宽度 640 的 indices 和 `topk_length`（combined_lens），再调用 `flash_mla_sparse_fwd`。Decode 不走这个 kernel，而是 `flash_mla_with_kvcache`：直接读两套量化 cache，SWA indices（128）与压缩 indices（512）分开，各自带 length。

## 4.1 运行环境与测试命令

环境：Python 3 + PyTorch，单卡；默认 cuda，其他设备用 `--device`。`--sink` 默认开启，`--no-sink` 关闭。`--phase` 默认 `prefill`。

<table>
  <colgroup><col width="110"/><col width="280"/><col width="250"/><col width="200"/></colgroup>
  <thead><tr><th>测试矩阵</th><th>配置</th><th>命令</th><th>备注</th></tr></thead>
  <tbody><tr><td>CSA prefill</td><td>query len 4…32K × page_size 64/128/256<br>kv_seqlen 16384，topk <b>640</b>，64 头，sink 开</td><td>python bench_dsv41_sparse_mla.py --impl 模块名:函数名 --csv csa.csv</td><td>36 用例，ID 如 CSA-P64-q4K</td></tr><tr><td>SWA prefill</td><td>同上 × page_size；窗口 128，64 头</td><td>python bench_dsv41_sparse_mla.py --mode swa --impl … --csv swa.csv</td><td>compress_ratio=0</td></tr><tr><td>decode</td><td>同一 q_len × page_size 矩阵；双 KV pool</td><td>加 --phase decode</td><td>ID 如 CSA-D-P64-q4K；FlashMLA wrapper 走 dual-cache kernel</td></tr><tr><td>FP8（可选）</td><td>默认 V4 584 B；可选 V41 528 B / uniform 512 B</td><td>加 --dtype fp8 [--fp8-layout v4|v41|uniform]</td><td>H20/SM90 默认 v4；uniform 只用于 requant workspace</td></tr><tr><td>attention sink</td><td>sink_weight [h_q]，生产对齐必开</td><td>默认开；--no-sink 关闭</td><td>与 topk_length 一起才是生产口径</td></tr></tbody>
</table>

## 4.2 算子签名与数据格式

Prefill（默认）签名与旧单 pool gather 相同，多一个可选的 `topk_length`。这里的 `kvcache` 是 **gather 之后的 BF16 workspace** 的微基准等价物（`flash_mla_sparse_fwd` 看到的那块），不是线上的两套量化页缓存。

```python
fn(Q, kvcache, block_ids, topk_ids, sink_weight, block_size, *, topk_length=None) -> out  # BF16 [num_batch, h_q, 512]
```

脚本只在 callable 接受 `topk_length` 时传入。参考实现会按 length 做 mask。

<table>
  <colgroup><col width="120"/><col width="280"/><col width="340"/></colgroup>
  <thead><tr><th>参数</th><th>形状与类型（bf16）</th><th>说明</th></tr></thead>
  <tbody><tr><td>Q</td><td>BF16 [num_batch, h_q, 512]</td><td>每 batch 一个 query token</td></tr><tr><td>kvcache</td><td>BF16 [blocks, page_size, 512]</td><td>单 pool，等价于 gather 后的 workspace；V = 全部 512 维</td></tr><tr><td>block_ids</td><td>int32 [num_batch, kv_seqlen/page_size]</td><td>页表（微基准；线上 prefill 在 kernel 之外做 gather）</td></tr><tr><td>topk_ids</td><td>int32 [num_batch, topk]</td><td>CSA：前 512 压缩位（可含 -1 洞）+ 后 128 窗口</td></tr><tr><td>topk_length</td><td>int32 [num_batch]</td><td>扫描前缀。列号 ≥ length 的槽位忽略（即使不是 -1）。前缀内部的 -1 仍然无效。默认长上下文 CSA=640、SWA=128，前缀铺满宽度</td></tr><tr><td>sink_weight</td><td>float32 [h_q] 或 None</td><td>attention sink；默认传入</td></tr><tr><td>block_size</td><td>int</td><td>page_size</td></tr></tbody>
</table>

Decode 另建两套 cache（`make_decode_inputs`）：`swa_kv` 与 CSA 的 `comp_kv`，各自的页表，以及分开的 index（SWA 128 + 压缩 512，logical 与 paged slot 都有）。同时给出拼好的 `topk_ids`：槽位指向 `cat(comp_flat, swa_flat)`，顺序是压缩段然后 SWA，`topk_length = extra_len + swa_len`。这是 `combine_topk_swa_indices` 的微基准对应物（前缀 + 尾部 -1），不是把内部 -1 洞压掉之后的有效个数。参考实现用两套 pool 各 gather 一次，再与 combined slots 对拍。

`--dtype fp8` 默认生成 **V4 584 B/token** 的 FlashMLA 分页 cache；`--fp8-layout v41` 生成 **V41/MXFP8 528 B/token**。两者都按 FlashMLA 的 block 布局先连续存 `page_size` 个 data row，再连续存 `page_size` 个 scale row，最终 view 为 `[num_blocks,page_size,1,bytes_per_token]`。Decode Q 保持 BF16。`--fp8-layout uniform` 才生成 512 B e4m3 的 q8kv8/TRTLLM requant workspace。输出均为 BF16 […, 512]。

<table>
  <colgroup><col width="200"/><col width="80"/><col width="460"/></colgroup>
  <thead><tr><th>布局</th><th>字节/token</th><th>用在哪</th></tr></thead>
  <tbody><tr><td>SM90 FlashMLA V4</td><td>584</td><td>448 fp8 nope + 64 bf16 RoPE + 7 个 UE8M0 scale（每 64 维）+ 1 B pad。Hopper / H20 默认（`--fp8-layout v4`）</td></tr><tr><td>SM100 FlashMLA V4.1 MXFP8</td><td>528</td><td>512 fp8（含 RoPE）+ 16 个 UE8M0 scale（每 32 维）；`--fp8-layout v41`</td></tr><tr><td>SM100 压缩 NVFP4</td><td>288</td><td>压缩 cache：256 e2m1 + 32 个 e4m3 scale（每 16 维）。本 bench 不生成这种布局</td></tr><tr><td>uniform 512 B e4m3</td><td>512</td><td>仅 TRTLLM-gen 与 requant workspace；显式 `--fp8-layout uniform`</td></tr></tbody>
</table>

## 4.3 内部计算逻辑与精度口径

| 步骤 | 操作 |
|---|---|
| ① 地址 | prefill：`row = block_ids[b, id//page] × page + id%page`。decode 参考：两套 pool 各自的 slot |
| ② 前缀 | 列号 ≥ `topk_length` 的槽位不参与；前缀里 id&lt;0 同样无效 |
| ③ Gather | 有效槽的 512 维 K；V = K。CSA 先压缩段再 SWA，一次 softmax |
| ④ QKᵀ | `/sqrt(512)`，无效位 -inf |
| ⑤ Softmax | 生产对齐要带 sink 列（默认开） |
| ⑥ PV | → [h_q, 512] BF16 |

bf16 prefill：rel L2 ≤ 0.02；fp8 与 decode：≤ 0.05（sparse decode kernel 强制 FP8 cache，BF16 decode 输入也在 wrapper 内转 V4）。fn 内全部计时。`q8kv8` 的 FP8 转换默认每次调用都做（`Q8KV8_CONV=each`），算进计时；`cached` 会藏掉转换，不能当对齐结果。

## 4.4 输入构建、通过条件、计时与输出列

| 项 | 说明 |
|---|---|
| 输入 | 每 batch 独立页表；Q/KV ~ N(0,1)/sqrt(512)。CSA 压缩段 randint；默认无 `-1`（`--invalid-frac` 可挖洞）。纯 SWA 为最后 128 个位置、不受 invalid-frac 影响。decode 的两套 pool 各自随机页表，压缩 pool 长度仍是 kv_seqlen（没有按 compress_ratio 缩短）。 |
| 通过条件 | 前 256 batch vs naive；cos≥0.999 且 rel≤阈值。decode 的 naive 按两套 pool gather，ref 走 combined slots。 |
| 计时 | 预热 10、测 100 取中位；每次前刷 256MB L2；host 墙钟 |
| FLOPs/字节（实际计算量） | 只计有效槽：`topk_ids≥0` 且列号 `< topk_length`。FLOPs = 2×Σvalid×h×(512+512)；字节 = Σvalid×每 token 字节。默认无 `-1` 洞；不按补头翻倍。 |
| 输出列 | case、phase、q_len、kv_seqlen、num_heads、topk、page_size、has_sink、topk_length、latency_us、TFLOPS、GB/s、cos_vs_ref、rel_err、pass |

未接 decode 双 cache 的实现：`pass=unsupported`，不记 latency。

## 4.5 与 hy4 DSA 的差别（勿混用）

| | hy4-flash DSA/SWA | DSv4.1 CSA |
|---|---|---|
| 名称 | DSA（全文 token top-k）/ SWA 分测 | **CSA**：压缩 KV top-k **与** SWA 同一次 attention |
| kernel | 一套 sparse prefill 打满 q_len | **prefill** `flash_mla_sparse_fwd`；**decode** `flash_mla_with_kvcache`（split-KV，双 cache） |
| topk | DSA 2048 **或** SWA 512 | CSA **640**（512+128）或纯 SWA 128 |
| QK / V | 576 / 512 | **512 / 512** |
| KV | 每层自己的全文 latent | 两套 pool：压缩 KV 跨层复用；SWA 每层自有 |
| sink / length | 可选 | 生产对齐 **必带** attn_sink 与 topk_length |

图示（布局仅供参考）：

![sparse MLA 算子数据流](img/sparse-mla-dataflow.png)

![一层注意力示意](img/dsv41-attn-layer.png)

## 4.6 分页 KV cache

page_size 不改计算量，只影响 gather。CSA 压缩段索引分散；SWA 段连续。线上 SWA 与压缩 cache 的 block size 可以不同；本微基准两套 pool 共用命令行里的 page_size。

## 4.7 Prefill、decode 与双 KV pool

| | Prefill | Decode |
|---|---|---|
| 生产 kernel | 两套量化 cache → dequant+gather → BF16 workspace → `flash_mla_sparse_fwd`（或 SM100 mega-attn / 可选 SM90 `q8kv8`） | `flash_mla_with_kvcache`（或 mega-attn decode）：直接读 SWA cache + extra 压缩 cache，不先汇成 BF16 workspace |
| 本 bench | `--phase prefill`：单 pool + `block_ids`；V4/V41 输入在 wrapper 计时区内 dequant 为 BF16 workspace | `--phase decode`：两套 pool；FP8 默认 V4 584 B，分开的 index/length；FlashMLA wrapper 直接调用 `flash_mla_with_kvcache` |
| 小 q | prefill kernel 没有 split-KV，q 很小时延迟会顶在 launch 地板上 | 要用 decode kernel 才有可比的延迟 |

对齐缺口与已经改过的点见 [4-align-notes.md](4-align-notes.md)。
