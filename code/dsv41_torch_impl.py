"""PyTorch math reference; supports prefill and dual-pool decode."""
from bench_dsv41_sparse_mla import ref_sparse_mla as torch_sparse

torch_sparse.SUPPORTS_DECODE = True
