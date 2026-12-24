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
maximum gradient error remained 1.2e-6.

The dV path now uses the validated key-tile schedule. Each 32-row key tile
walks every query tile, computes its 32x32 score block with simdgroup matrix
fragments, reuses one shared denominator per query row, and writes dV once.
The full fused backward check remains within 2.4e-6 gradient error for the
tested dimension-128 case. Warm end-to-end backward timing improved from about
20.6 ms to 18.3 ms at length 256, dimension 64, window 64, and from 151.1 ms
to 120.3 ms at length 512, dimension 64, window 128. These timings exclude the
first-run compilation cost by using the second invocation in the same process.

For dimension 128, the score path streams the head dimension in 8-wide slices.
Keeping complete float Q and K tiles in threadgroup memory exceeded the M1's
32 KB limit, while the streamed layout stays within the limit and preserves
gradient accuracy.

The dK path now uses the same key-tile ownership and denominator reuse. Each
query row also computes its `sum(P * dP)` correction once in shared memory.
The integrated backward check remains below `1.2e-6` gradient error for the
tested dimension-128 case. A warm length-256, dimension-64, window-64 run took
about `6.7 ms`, compared with `20.5 ms` for the previous scalar dK/dV path.
Compilation is excluded from that comparison.

An overlap-aware experiment widens the dK/dV ownership unit from 32 to 64 key
rows. Two simdgroups compute adjacent 32x32 score halves after sharing the
same query-tile load. This is numerically correct, including the dimension-128
streamed path, but it is not universally faster. On the tested M1 setup the
512-thread group loses occupancy for the smallest and largest cases, so the
dispatcher currently selects the 64-row version only for sequence lengths from
768 through 1535 and keeps the 32-row kernel elsewhere.

Longer warmed comparisons against the pre-tiled scalar dK/dV path show the
scaling benefit. At length 512 and window 128, fused backward fell from about
`155 ms` to `15 ms`. At length 1024 and window 256, it fell from `1.78 s` to
`46 ms`. The optimized length-2048, window-512 run took `195 ms` with
`7.2e-7` gradient error. The scalar length-2048 comparison hit an internal
Metal command-buffer error, so no baseline number is reported for that case.
