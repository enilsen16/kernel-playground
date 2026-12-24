# Query-owned local-attention backward prototype

`benchmark_query_owned_backward.py` assigns one threadgroup to each 32-row
query tile. The group computes the local softmax statistics once, accumulates
that tile's dK and dV contributions, and writes a partial gradient plane. MLX
reduces the query-tile planes after the kernel, so no atomic updates are used.

This is the complementary schedule to the key-owned kernels in
`benchmark_sliding_attention.py`. It is useful for measuring whether sliding
window overlap favors query ownership on Apple GPUs.

## Validation and timing

The prototype matches MLX autograd with maximum error below `1e-6` at:

- length 256, dimension 64, window 64
- length 512, dimension 64, window 128

Warm dK/dV-only timings were `6.9 ms` at length 256 and `8.2 ms` at length
512. The current key-owned `_metal_gradients` call, which also includes dQ,
took `4.0 ms` and `11.6 ms` respectively. The comparison is directional since
the key-owned timing includes dQ and the query-owned prototype includes an
explicit partial-plane reduction.

The prototype currently supports windows up to 128. Larger windows require
either a second key-range pass or a larger query tile because one 256-thread
group cannot cover the full `window + query_tile - 1` key span.

## Simdgroup score tile experiment

The default path now computes each owned 32x32 QK score block with 8x8
simdgroup matrix fragments. Use `--scalar` for the original path. Both variants
match MLX autograd below `1e-6` on the tested length-256 and length-512 cases.

The optimization is mixed. With warm runs, the simdgroup version reached
`10.4 ms` versus `23.2 ms` at length 128, but took `13.9 ms` versus `7.4 ms`
at length 256 and `20.7 ms` versus `16.9 ms` at length 512. The current
simdgroup implementation only accelerates the owned QK score tile. Scalar
denominator and dP work still dominate, and one simdgroup performs the score
matrix work while the rest of the threadgroup waits.
