# dV tile ownership for sliding-window attention

The backward dV update for a causal local window is

```text
dV[k, :] = sum over q where k <= q and k >= q - window + 1
           softmax(Q[q] K[q, local_keys]) [k] * dO[q, :]
```

The important scheduling fact is that the reduction is over query rows. A
threadgroup that owns a key/value tile must therefore visit every query tile
that can contribute to that key tile. Processing only the query tile with the
same tile index drops contributions from later query rows and produces a large
gradient error.

`benchmark_dv_keytile.py` is a scalar correctness prototype for this schedule.
It gives each threadgroup one contiguous key tile, loops over all query tiles,
and writes the tile once. The scalar score and denominator calculations are
intentional. They make ownership and boundary handling testable before adding
simdgroup matrix fragments.

## Online references

- [FlashAttention `compute_dq_dk_dv_1colblock`](https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/src/flash_bwd_kernel.h)
  assigns one column/K block to a program and iterates `m_block` over all
  eligible query blocks. Its `acc_dv` is accumulated inside that loop and
  written after the loop.
- [FlashAttention-2 paper](https://arxiv.org/abs/2307.08691) describes the
  split-Q/split-KV tiled backward organization and the need to reduce partial
  dV contributions when work is split across query blocks.
- [MLX fast metal kernels](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html)
  documents the custom-kernel launch model used by the prototype.

## Porting plan

1. Keep one key tile as the ownership unit and retain the full query-tile loop.
2. Load each query and dO tile once into threadgroup memory.
3. Compute the full row max/denominator over the local window, then evaluate
   only the owned key tile's probabilities.
4. Accumulate `P^T dO` in registers and write dV once per key tile.
5. Validate against MLX autograd for short and long windows before changing dK.

The current prototype is not expected to beat the existing kernel. Its purpose
is to prevent the ownership bug from being hidden by a faster but incomplete
simdgroup implementation.

## Validation

Using the MLX environment in the Qwen run directory, the prototype matches MLX
autograd for dV with a maximum absolute error of `3.6e-7` at length 64,
dimension 64, and window 16. At length 128 and window 32 the error is
`7.2e-7`. These runs exercise multiple query tiles for each key tile.

The `--simdgroup` variant replaces only the owned 32x32 score tile with 8x8
matrix fragments. It also matches autograd at length 256 and window 64 with
error below `1e-6`. Its mean timing was 24.9 ms versus 29.3 ms for the scalar
prototype at length 128, but 57.4 ms versus 45.1 ms at length 256. The larger
case shows that scalar softmax-denominator recomputation is now the bottleneck.

The prototype now computes one full-window denominator per query row in
threadgroup memory and reuses it across all output lanes. At length 128 and
window 32 this reduced the simdgroup timing to `1.0 ms`. At length 256 and
window 64 it reached `3.5 ms`, with maximum error still below `1e-6`. A length
512, window 128 run remained within `1.2e-6` error and took `6.0 ms`.

Denominators are still recomputed once per key-tile owner group. Eliminating
that cross-group duplication will require either a separate LSE/denominator
pass or a producer-consumer schedule, so it should be evaluated after this
local reuse optimization is integrated into the full backward path.
