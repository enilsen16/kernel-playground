# Sliding-window attention benchmark

`benchmark_sliding_attention.py` contains a correctness-first MLX reference for dense and local causal attention. The banded path computes only each query's local key range and matches the dense masked result to float32 error.

The reference is useful for validating masks and timing. Its in-process `mx.get_peak_memory()` comparison should not be interpreted as a memory-reduction result. MLX's allocator retains buffers between the dense and banded measurements, so both paths can report the same high-water mark. A production memory claim requires separate processes or a fused Metal kernel that never materializes the dense score matrix.

Example:

```sh
runs/fwem/mlx/bin/python -m memory.benchmark_sliding_attention \
  --length 2048 --dim 64 --window 256 --chunk 128 --backward
```

The benchmark also includes a fused Metal forward kernel through
`mx.fast.metal_kernel`. It computes local scores, softmax normalization, and
the V accumulation without allocating the score matrix. At 2,048 tokens,
dimension 64, and a 256-token window, it used about 2.1 MB peak versus 19.9 MB
for dense attention, a 9.5x reduction, with maximum forward error below 4e-7.
The first kernel is slower because it recomputes each Q·K dot product for every
output feature. A fused backward kernel is not implemented yet.
