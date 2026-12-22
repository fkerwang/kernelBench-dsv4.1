# Neutral CSA acceptance prompt (no outcome bias)

Use this template for multi-model reviews. Do **not** say “expect ACCEPT”,
“flip REJECT”, “should pass after fix”, or similar.

```
Review DeepSeek-V4.1 CSA bench alignment against production ops.

Inspect (code evidence required; docs alone are insufficient):
- /home/ws/kernelbench/dsv41_src/code/bench_dsv41_sparse_mla.py
- /home/ws/kernelbench/tch27/dsv41_code/dsv41_{fmbf16,flashmla,q8kv8,torch}_impl.py
- /home/ws/kernelbench/dsv41_src/docs/4-align-notes.md
- /home/ws/kernelbench/dsv41_src/docs/4-sparse-mla.md

For each item, report PASS or FAIL with file:line or API evidence:
1. Prefill path uses flash_mla_sparse_fwd (or documented prefill-only op), not the decode kernel
2. Decode API exposes separate SWA and compressed KV pools and separate index/length tensors
3. attn_sink is on by default; topk_length is on the API; q8kv8 accepts sink; Q8KV8_CONV defaults to each
4. Decode wrappers that claim GPU support call flash_mla_with_kvcache with dual caches, sink, and lengths; SUPPORTS_DECODE matches behavior
5. --dtype fp8 layout: state the default bytes/token and how v41 / uniform are selected

Then give one of: ACCEPT | ACCEPT_WITH_GAPS | REJECT, with a short factual rationale.
List residual gaps you observe even if the five items pass.
Append one line to /home/ws/kernelbench/watchdog-tasks.txt:
# review-<model>: <VERDICT> | <brief>
No git, no email, no watchdog loops.
```
