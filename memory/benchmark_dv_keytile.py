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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--tile", type=int, default=32)
    parser.add_argument("--qtile", type=int, default=32)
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
    got = keytile_dv(q, k, v, do, scale, args.window, args.tile, args.qtile)
    mx.eval(got, ref_dv)
    err = float(mx.max(mx.abs(got - ref_dv)).item())
    rel = float((mx.max(mx.abs(got - ref_dv)) /
                 mx.maximum(mx.max(mx.abs(ref_dv)), mx.array(1e-12))).item())
    start = perf_counter()
    for _ in range(3):
        got = keytile_dv(q, k, v, do, scale, args.window, args.tile, args.qtile)
        mx.eval(got)
    elapsed = (perf_counter() - start) / 3
    print({"length": args.length, "dim": args.dim, "window": args.window,
           "tile": args.tile, "qtile": args.qtile,
           "max_error": err, "relative_error": rel,
           "seconds": elapsed})


if __name__ == "__main__":
    main()
