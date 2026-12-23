"""Correctness prototype for key-tile-owned sliding-attention dV.

Each threadgroup owns one contiguous tile of key/value rows.  It walks every
query tile that can see that key tile and writes the tile once.  The score and
softmax work is deliberately scalar here.  This isolates dV ownership and
query-block coverage before introducing simdgroup matrix operations.
"""
import argparse
from time import perf_counter

import mlx.core as mx


def keytile_dv(q, k, v, do, scale, window, tile=32, qtile=32, lanes_per_key=8):
    length, dim = q.shape[1], q.shape[2]
    assert tile * lanes_per_key <= 1024
    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint tile_id = thread_position_in_grid.x / {tile * lanes_per_key}u;
        uint lane = tid % {lanes_per_key}u;
        uint key_off = tid / {lanes_per_key}u;
        uint key = tile_id * {tile}u + key_off;
        if (key >= {length}u) return;
        for (uint col = lane; col < {dim}u; col += {lanes_per_key}u) {{
            float acc = 0.0f;
            // The key tile owner must visit every query tile, not only the
            // query tile with the same tile_id.
            for (uint qb = 0u; qb < {length}u; qb += {qtile}u) {{
                uint qe = min(qb + {qtile}u, {length}u);
                for (uint i = qb; i < qe; ++i) {{
                    uint first = i + 1u > {window}u ? i + 1u - {window}u : 0u;
                    if (key < first || key > i) continue;
                    float denom = 0.0f;
                    for (uint j = first; j <= i; ++j) {{
                        float s = 0.0f;
                        for (uint z = 0u; z < {dim}u; ++z)
                            s += q[i * {dim}u + z] * k[j * {dim}u + z];
                        denom += metal::exp(s * {scale}f);
                    }}
                    float score = 0.0f;
                    for (uint z = 0u; z < {dim}u; ++z)
                        score += q[i * {dim}u + z] * k[key * {dim}u + z];
                    float p = metal::exp(score * {scale}f) / denom;
                        acc += p * grad[i * {dim}u + col];
                }}
            }}
            out[key * {dim}u + col] = acc;
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"keytile_dv_{length}_{dim}_{window}_{tile}_{qtile}",
        input_names=["q", "k", "v", "grad"], output_names=["out"],
        source=source, compile_options={"math_mode": "fast"})
    groups = (length + tile - 1) // tile
    return kernel(
        inputs=[q.reshape(-1), k.reshape(-1), v.reshape(-1), do.reshape(-1)],
        grid=(groups * tile * lanes_per_key, 1, 1),
        threadgroup=(tile * lanes_per_key, 1, 1),
        output_shapes=[q.shape], output_dtypes=[q.dtype])[0]


def keytile_dv_simdgroup(q, k, v, do, scale, window, tile=32, qtile=32,
                         lanes_per_key=8):
    """Key-tile dV with a simdgroup QK score tile.

    This intentionally keeps the scalar denominator reduction from
    ``keytile_dv``. Only the owned query-tile/key-tile scores use simdgroup
    matrix fragments, which makes correctness failures easy to localize.
    The first simdgroup computes the 32x32 tile and all threads consume it
    after the barrier.
    """
    length, dim = q.shape[1], q.shape[2]
    if tile != 32 or qtile != 32 or dim % 8 != 0:
        raise ValueError("simdgroup prototype requires tile=qtile=32 and dim divisible by 8")
    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint tile_id = thread_position_in_grid.x / {tile * lanes_per_key}u;
        uint lane = tid % {lanes_per_key}u;
        uint key_off = tid / {lanes_per_key}u;
        uint key = tile_id * {tile}u + key_off;
        threadgroup float q_tile[32 * {dim}];
        threadgroup float k_tile[{dim} * 32];
        threadgroup float score_tile[32 * 32];
        threadgroup float denom_tile[32];
        if (key < {length}u) {{
            for (uint qb = 0u; qb < {length}u; qb += 32u) {{
                // Load a complete Q tile and the owned K tile. K is stored
                // dimension-major so each 8x8 fragment has unit row stride.
                for (uint x = tid; x < 32u * {dim}u; x += {tile * lanes_per_key}u) {{
                    uint r = x / {dim}u;
                    uint d = x % {dim}u;
                    uint gr = qb + r;
                    q_tile[x] = gr < {length}u ? q[gr * {dim}u + d] : 0.0f;
                }}
                for (uint x = tid; x < {dim}u * 32u; x += {tile * lanes_per_key}u) {{
                    uint d = x / 32u;
                    uint r = x % 32u;
                    uint gr = tile_id * 32u + r;
                    k_tile[x] = gr < {length}u ? k[gr * {dim}u + d] : 0.0f;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid < 32u) {{
                    simdgroup_matrix<float, 8, 8> acc[4][4];
                    for (uint i = 0u; i < 4u; ++i)
                        for (uint j = 0u; j < 4u; ++j)
                            acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint kk = 0u; kk < {dim}u; kk += 8u) {{
                        simdgroup_matrix<float, 8, 8> kf[4];
                        simdgroup_matrix<float, 8, 8> qf[4];
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_load(kf[j], &k_tile[kk * 32u + j * 8u], 32u, false);
                        for (uint i = 0u; i < 4u; ++i)
                            simdgroup_load(qf[i], &q_tile[i * 8u * {dim}u + kk], {dim}u);
                        for (uint i = 0u; i < 4u; ++i)
                            for (uint j = 0u; j < 4u; ++j)
                                simdgroup_multiply_accumulate(acc[i][j], qf[i], kf[j], acc[i][j]);
                    }}
                    for (uint i = 0u; i < 4u; ++i)
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_store(acc[i][j], &score_tile[i * 8u * 32u + j * 8u], 32u);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Compute each row's full-window softmax denominator once.
                // Every output lane below reuses this value instead of
                // repeating the reduction for every key and output column.
                if (tid < 32u) {{
                    uint i = qb + tid;
                    float denom = 0.0f;
                    if (i < {length}u) {{
                        uint first = i + 1u > {window}u ? i + 1u - {window}u : 0u;
                        for (uint j = first; j <= i; ++j) {{
                            float s = 0.0f;
                            for (uint z = 0u; z < {dim}u; ++z)
                                s += q[i * {dim}u + z] * k[j * {dim}u + z];
                            denom += metal::exp(s * {scale}f);
                        }}
                    }}
                    denom_tile[tid] = denom;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Every owner lane consumes its score row. The denominator
                // still covers the entire local window, including keys in
                // other tiles.
                for (uint col = lane; col < {dim}u; col += {lanes_per_key}u) {{
                    if (key >= {length}u) continue;
                    float partial = 0.0f;
                    for (uint i = qb; i < min(qb + 32u, {length}u); ++i) {{
                        uint first = i + 1u > {window}u ? i + 1u - {window}u : 0u;
                        if (key < first || key > i) continue;
                        float p = metal::exp(score_tile[(i - qb) * 32u + key_off] * {scale}f) /
                                  denom_tile[i - qb];
                        partial += p * grad[i * {dim}u + col];
                    }}
                    // Multiple query tiles contribute to the same output.
                    // Accumulate in a register local to this owner lane.
                    if (qb == 0u) out[key * {dim}u + col] = partial;
                    else out[key * {dim}u + col] += partial;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
    """
    header = "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;"
    kernel = mx.fast.metal_kernel(
        name=f"keytile_dv_simdgroup_{length}_{dim}_{window}_{tile}_{qtile}",
        input_names=["q", "k", "v", "grad"], output_names=["out"],
        header=header, source=source, compile_options={"math_mode": "fast"})
    groups = (length + tile - 1) // tile
    return kernel(
        inputs=[q.reshape(-1), k.reshape(-1), v.reshape(-1), do.reshape(-1)],
        grid=(groups * tile * lanes_per_key, 1, 1),
        threadgroup=(tile * lanes_per_key, 1, 1),
        output_shapes=[q.shape], output_dtypes=[q.dtype])[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--tile", type=int, default=32)
    parser.add_argument("--qtile", type=int, default=32)
    parser.add_argument("--simdgroup", action="store_true")
    args = parser.parse_args()

    mx.random.seed(7)
    q = mx.random.normal((1, args.length, args.dim), dtype=mx.float32)
    k = mx.random.normal((1, args.length, args.dim), dtype=mx.float32)
    v = mx.random.normal((1, args.length, args.dim), dtype=mx.float32)
    do = mx.random.normal((1, args.length, args.dim), dtype=mx.float32)
    scale = args.dim ** -0.5

    def reference(q, k, v):
        scores = (q @ k.swapaxes(-1, -2)) * scale
        pos = mx.arange(args.length)[None, None, :]
        row = mx.arange(args.length)[None, :, None]
        scores = mx.where((pos <= row) & (pos >= row - args.window + 1), scores, -mx.inf)
        return mx.softmax(scores, axis=-1) @ v

    # dV for the reference local attention, using the same upstream gradient.
    def loss(q, k, v):
        return (reference(q, k, v) * do).sum()
    _, (_, _, ref_dv) = mx.value_and_grad(loss, argnums=(0, 1, 2))(q, k, v)
    fn = keytile_dv_simdgroup if args.simdgroup else keytile_dv
    got = fn(q, k, v, do, scale, args.window, args.tile, args.qtile)
    mx.eval(got, ref_dv)
    err = float(mx.max(mx.abs(got - ref_dv)).item())
    rel = float((mx.max(mx.abs(got - ref_dv)) /
                 mx.maximum(mx.max(mx.abs(ref_dv)), mx.array(1e-12))).item())
    start = perf_counter()
    for _ in range(3):
        got = fn(q, k, v, do, scale, args.window, args.tile, args.qtile)
        mx.eval(got)
    elapsed = (perf_counter() - start) / 3
    print({"length": args.length, "dim": args.dim, "window": args.window,
           "tile": args.tile, "qtile": args.qtile,
           "max_error": err, "relative_error": rel,
           "seconds": elapsed})


if __name__ == "__main__":
    main()
