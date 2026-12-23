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
output feature. The benchmark now also supplies a custom VJP with fused Metal
dQ, dK, and dV kernels. At 1,024 tokens, dimension 64, and a 128-token window,
fused forward plus backward used 3.7 MB versus 17.0 MB for dense autograd, a
4.6x reduction. Maximum gradient error was 1.2e-6. The backward kernels
recompute local scores instead of retaining them, trading compute for memory.

The forward kernel now uses one threadgroup per query row. Lanes cooperatively
compute the local score vector into threadgroup memory, then reuse it across
all output features. This preserves the fused memory behavior and gradient
checks. The first threadgroup schedule is currently slower than the earlier
version because softmax reduction and barriers dominate, so it is an
optimization experiment rather than a measured speedup.

The softmax reduction now uses separate shared-memory slots for each
simdgroup's maximum and denominator, followed by synchronized cross-group
reductions. The corrected kernel matches the reference with maximum forward
error 3e-7 and gradient error 1.2e-6. On a warmed 1,024-token, dimension-64,
window-128 run, fused forward took about 1.0 ms versus 4.0 ms for the MLX
banded reference and 22.9 ms for dense attention. Compilation is excluded from
that comparison.

The dQ backward kernel now shares each query row's score vector and softmax
statistics across its output lanes. On a 1,024-token case, fused backward
timing fell from roughly 0.54 s to 0.48 s in the reference harness, while the
maximum gradient error remained 1.2e-6. dK and dV still recompute scores per
output element and are the next backward bottleneck.
