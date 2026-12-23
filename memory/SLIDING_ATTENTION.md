# Sliding-window attention benchmark

`benchmark_sliding_attention.py` contains a correctness-first MLX reference for dense and local causal attention. The banded path computes only each query's local key range and matches the dense masked result to float32 error.

The reference is useful for validating masks and timing. Its in-process `mx.get_peak_memory()` comparison should not be interpreted as a memory-reduction result. MLX's allocator retains buffers between the dense and banded measurements, so both paths can report the same high-water mark. A production memory claim requires separate processes or a fused Metal kernel that never materializes the dense score matrix.

Example:

```sh
runs/fwem/mlx/bin/python -m memory.benchmark_sliding_attention \
  --length 2048 --dim 64 --window 256 --chunk 128 --backward
```
