# 4. DSA / SWA sparse MLA

> 参考代码：[code/bench_dsv41_sparse_mla.py](../code/bench_dsv41_sparse_mla.py)（仅供参考，口径以本文为准）

> **来源模型：DeepSeek-V4.1-Flash-1017（DeepseekV41ForCausalLM）。** 四个测例均来自同一套 `text_config`。每层有 SWA（窗口 128）；`compress_ratio > 0` 的层另 gather `index_topk=512`；64 头；prefill 和 decode 同一 kernel，只差 query token 数。

下表数值取自 checkpoint 的 `config.json` / `text_config`。本测例的 DSA / SWA 头数、top-k、窗口与模型在 TP1 下逐项一致；kv_seqlen 16384 与 page_size 由业务给定，与模型无关。

<table>
  <colgroup><col width="260"/><col width="280"/><col width="200"/></colgroup>
  <thead><tr><th>config.json 字段</th><th>DeepSeek-V4.1-Flash-1017</th><th>本测例取值</th></tr></thead>
  <tbody><tr><td>architectures</td><td>DeepseekV41ForCausalLM</td><td>—</td></tr><tr><td>hidden_size</td><td>5120</td><td>不影响本 kernel</td></tr><tr><td>注意力组成</td><td>每层 SWA 128；compress_ratio ∈ {0,1,2}；index_topk 512</td><td>DSA + SWA 两种 gather</td></tr><tr><td>num_attention_heads</td><td>64</td><td>64</td></tr><tr><td>index_topk</td><td>512</td><td>512（DSA）</td></tr><tr><td>sliding_window</td><td>128</td><td>128（SWA）</td></tr><tr><td>head_dim / rope</td><td>512 = nope 448 + rope 64</td><td>QK 512，V 448</td></tr></tbody>
</table>

## 4.1 运行环境与测试命令

环境：Python 3 + PyTorch，单卡运行；默认在 cuda 上跑，其他设备用 --device 指定（如 npu，需对应 torch 插件）。

<table>
  <colgroup><col width="110"/><col width="250"/><col width="260"/><col width="180"/></colgroup>
  <thead><tr><th>测试矩阵</th><th>配置</th><th>命令</th><th>备注</th></tr></thead>
  <tbody><tr><td>DSA 全矩阵</td><td>query len 4、8、16、32、64、128、512、1K、4K、8K、16K、32K × page_size 64 / 128 / 256<br>kv_seqlen 16384，topk 512，64 头</td><td>python bench_dsv41_sparse_mla.py --impl 模块名:函数名 --csv dsa.csv</td><td>36 个用例，用例 ID 如 DSA-P64-q4K</td></tr><tr><td>SWA 全矩阵</td><td>query len 同上 × page_size 64 / 128 / 256<br>窗口 128（最近 128 个位置），64 头</td><td>python bench_dsv41_sparse_mla.py --mode swa --impl 模块名:函数名 --csv swa.csv</td><td>36 个用例，用例 ID 如 SWA-P64-q4K</td></tr><tr><td>FP8 模式（可选）</td><td>Q 和 KV 都是 FP8（512 字节 uniform e4m3，见 4.2）</td><td>上面命令加 --dtype fp8</td><td>不支持的组合在结果里填「不支持」</td></tr><tr><td>attention sink（可选）</td><td>sink_weight [h_q] 作为额外一列 logit 参与 softmax</td><td>上面命令加 --sink</td><td>模型有 attention sink，默认不传</td></tr></tbody>
</table>

只跑部分用例时用 --q-lens、--page-sizes 指定，如 --q-lens 4 64 --page-sizes 64。

## 4.2 算子签名与数据格式

接入方式：把 kernel 包成与 ref_sparse_mla 同签名同输出的函数，用 --impl 接入，直接复用脚本的输入构建、计时和精度检查；也可以按自己的框架改写调用，只要输入、计算逻辑和精度口径与本节一致。不传 --impl 时测的是 PyTorch 参考实现。

```python
fn(Q, kvcache, block_ids, topk_ids, sink_weight, block_size) -> out  # BF16 [num_batch, h_q, 448]
```

<table>
  <colgroup><col width="120"/><col width="280"/><col width="340"/></colgroup>
  <thead><tr><th>参数</th><th>形状与类型（--dtype bf16）</th><th>说明</th></tr></thead>
  <tbody><tr><td>Q</td><td>BF16 [num_batch, h_q, 512]</td><td>每个 batch 一个 query token，num_batch 即 query len；512 = nope 448 + rope 64</td></tr><tr><td>kvcache</td><td>BF16 [blocks, page_size, 512]</td><td>分页 latent KV cache，h_kv = 1，所有头共享；V 就是 K 的前 448 维（nope）</td></tr><tr><td>block_ids</td><td>int32 [num_batch, kv_seqlen / page_size]</td><td>每个 batch 自己的页表，把逻辑页映射到物理页</td></tr><tr><td>topk_ids</td><td>int32 [num_batch, topk]</td><td>每个 query token 要看的逻辑位置；-1 表示无效</td></tr><tr><td>sink_weight</td><td>float32 [h_q] 或 None</td><td>attention sink logit，默认 None</td></tr><tr><td>block_size</td><td>int</td><td>即 page_size</td></tr></tbody>
</table>

FP8 模式（--dtype fp8，Q 和 KV 都是 FP8）：Q 为 uint8 [num_batch, h_q, 512]，kvcache 为 uint8 [blocks, page_size, 512]，与 DeepSeekV4UniformFP8KVPool（448 nope + 64 rope 全 e4m3）一致；输出仍是 BF16 [num_batch, h_q, 448]。每个 token（Q 为每个 token 每个头）512 字节：

<table>
  <colgroup><col width="120"/><col width="420"/><col width="200"/></colgroup>
  <thead><tr><th>字节范围</th><th>内容</th><th>数据类型</th></tr></thead>
  <tbody><tr><td>0–447</td><td>448 维 nope</td><td>float8_e4m3</td></tr><tr><td>448–511</td><td>64 维 rope</td><td>float8_e4m3</td></tr></tbody>
</table>

## 4.3 内部计算逻辑与精度口径

每个 query token（共 num_batch 个）独立执行 5 步，其中 ② 是访存主体，③⑤ 是两个小 GEMM：

<table>
  <colgroup><col width="150"/><col width="590"/></colgroup>
  <thead><tr><th>步骤</th><th>操作</th></tr></thead>
  <tbody><tr><td>① 地址计算</td><td>用页表把 topk_ids 里的逻辑位置换成 KV cache 行号：row = block_ids[b, id // page_size] × page_size + id % page_size；id &lt; 0 的位置标为无效</td></tr><tr><td>② Gather</td><td>按行号 gather 出 topk 个 512 维 latent 作为 K，其前 448 维即 V</td></tr><tr><td>③ QKᵀ</td><td>得到 [h_q, topk] 的分数，除以 sqrt(512)，无效位置置 -inf</td></tr><tr><td>④ Softmax</td><td>传了 sink 时把 sink_weight 作为额外一列拼进 softmax，算完去掉</td></tr><tr><td>⑤ PV</td><td>与 V 相乘得到 [h_q, 448] 输出，舍入到 BF16</td></tr></tbody>
</table>

参考实现是脚本里的 naive_sparse_mla（FP32 计算）；FP8 模式下参考实现在反量化后的输入上计算，只衡量 kernel 本身的误差。

<table>
  <colgroup><col width="150"/><col width="590"/></colgroup>
  <thead><tr><th>项</th><th>规定</th></tr></thead>
  <tbody><tr><td>bf16 模式</td><td>相对 L2 误差 ≤ 0.02，按 BF16 计算即可满足。</td></tr><tr><td>fp8 模式</td><td>kernel 直接读 512 字节格式的输入；相对 L2 误差放宽到 ≤ 0.05，允许 softmax 概率 P 用 FP8（e4m3）参与 P·V。</td></tr><tr><td>计时范围</td><td>fn 内的全部工作都计时，包括厂商自己需要的页表索引换算、补头、格式转换；只有输入构建不计时。</td></tr><tr><td>缓存</td><td>真实推理里 Q、KV cache、页表和 topk_ids 每步都会变，不得跨调用缓存由它们派生的数据或输出。</td></tr></tbody>
</table>

## 4.4 输入构建、通过条件、计时与输出列

<table>
  <colgroup><col width="150"/><col width="590"/></colgroup>
  <thead><tr><th>项</th><th>说明</th></tr></thead>
  <tbody><tr><td>输入构建</td><td>每个 batch 是一条 kv_seqlen 长的序列的 1 个 query token；物理页池为单条序列所需页数的 2 倍，每个 batch 独立随机页表。Q、kvcache ~ N(0,1)/sqrt(512)。DSA：topk_ids = randint(0, 16384)，可重复，10% 置 -1；SWA：topk_ids 为最后 128 个位置，全部有效。fp8 模式由同一组 BF16 张量量化得到。固定 seed，各方拿到相同输入。</td></tr><tr><td>通过条件<br>（pass 列）</td><td>每个用例取前 256 个 batch 与 naive_sparse_mla 对比；余弦相似度 ≥ 0.999 且相对 L2 误差 ≤ 0.02（fp8 模式 ≤ 0.05）才算通过，pass=yes 的结果才有效。</td></tr><tr><td>计时方法</td><td>预热 10 次，测 100 次取中位数，每次前刷 256 MB L2；用 host 墙钟计时（调用前后各同步一次设备），含 kernel launch 等 host 开销。</td></tr><tr><td>FLOPs 与字节</td><td>按全部 topk 槽位计（含 10% 无效索引）：FLOPs = 2 × num_batch × h_q × topk × (512 + 448)；字节 = num_batch × topk × 每 token 字节（bf16 1024 B，fp8 512 B），为 gather 总量，不扣缓存复用。</td></tr><tr><td>输出列</td><td>case、q_len、kv_seqlen、num_heads、topk、page_size、latency_us、TFLOPS、GB/s、cos_vs_ref、rel_err、pass。汇总时以 latency_us 为准。更细粒度特征见 0.4。</td></tr></tbody>
</table>

## 4.5 算子数据流与在一层注意力里的位置

![sparse MLA 算子数据流](img/sparse-mla-dataflow.png)

图 1：sparse MLA 算子数据流（对每个 query token 独立执行 ① 地址计算 → ② Gather → ③ QKᵀ → ④ 带 sink 的 softmax → ⑤ PV）

算子输入 Q 来自低秩投影得到 512 维；KV latent 写入分页 / 窗口 cache；DSA 的 topk_ids 由 indexer 选出，SWA 是最近 128 个位置。kernel 输出再经分组 o_proj，这些投影都是 GEMM，不在本测例，本测例只测下图红框里的 sparse MLA kernel。

![DeepSeek-V4.1 一层注意力的数据流](img/dsv41-attn-layer.png)

图 2：DeepSeek-V4.1 一层注意力的数据流（红框为本测例的 sparse MLA kernel，灰框为 GEMM；图自 hy4-flash 示意改名，布局仅供参考）

## 4.6 分页 KV cache 寻址与 page_size

KV cache 按 page_size 个 token 一页分页存放，页表 block_ids 把逻辑页映射到打乱的物理页。page_size 不改变计算量，只影响 gather 效率：

- DSA：索引随机分散，几乎每个都落在不同页；
- SWA：128 个连续位置只跨几页，页越大连续读越长。

![分页 KV cache 寻址](img/paged-kv-cache.png)

图 3：分页 KV cache 寻址（逻辑位置 → 页表 block_ids → 物理页，对比 DSA 分散访存与 SWA 连续访存）
