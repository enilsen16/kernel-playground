"""Compare dense and banded sliding-window attention in MLX.

This is a reference benchmark for the memory-saving idea. The banded path
never constructs the full LxL score matrix. It is intentionally written in
MLX primitives so its correctness and memory behavior can be measured before
moving the operation into a fused Metal kernel.
"""
import argparse
import json
from time import perf_counter

import mlx.core as mx


def fused_sliding_attention(q, k, v, scale, window):
    """Fused Metal forward path with no materialized score matrix."""
    length, dim = q.shape[1], q.shape[2]
    source = f"""
        uint index = thread_position_in_grid.x;
        uint row = index / {dim};
        uint col = index % {dim};
        if (row >= {length}u) return;
        uint first = row + 1 > {window}u ? row + 1 - {window}u : 0u;
        float max_score = -INFINITY;
        for (uint key = first; key <= row; ++key) {{
            float score = 0.0f;
            for (uint d = 0; d < {dim}u; ++d)
                score += q[row * {dim}u + d] * k[key * {dim}u + d];
            score *= {scale}f;
            max_score = max(max_score, score);
        }}
        float denom = 0.0f;
        for (uint key = first; key <= row; ++key) {{
            float score = 0.0f;
            for (uint d = 0; d < {dim}u; ++d)
                score += q[row * {dim}u + d] * k[key * {dim}u + d];
            denom += metal::exp(score * {scale}f - max_score);
        }}
        float value = 0.0f;
        for (uint key = first; key <= row; ++key) {{
            float score = 0.0f;
            for (uint d = 0; d < {dim}u; ++d)
                score += q[row * {dim}u + d] * k[key * {dim}u + d];
            value += metal::exp(score * {scale}f - max_score) / denom * v[key * {dim}u + col];
        }}
        out[index] = value;
    """
    kernel = mx.fast.metal_kernel(
        name=f"sliding_attention_{length}_{dim}_{window}",
        input_names=["q", "k", "v"], output_names=["out"], source=source,
        compile_options={"math_mode": "fast"})
    return kernel(inputs=[q.reshape(-1), k.reshape(-1), v.reshape(-1)],
                  grid=(length * dim, 1, 1), threadgroup=(256, 1, 1),
                  output_shapes=[q.shape], output_dtypes=[q.dtype])[0]


def dense_attention(q, k, v, scale):
    scores = (q @ k.swapaxes(-1, -2)) * scale
    return mx.softmax(scores, axis=-1) @ v


def sliding_attention(q, k, v, scale, window, chunk=128):
    length = q.shape[1]
    outputs = []
    for start in range(0, length, chunk):
        stop = min(length, start + chunk)
        # Local causal attention. Each query row sees at most `window` keys.
        key_start = max(0, start - window + 1)
        q_chunk = q[:, start:stop, :]
        k_chunk = k[:, key_start:stop, :]
        v_chunk = v[:, key_start:stop, :]
        scores = (q_chunk @ k_chunk.swapaxes(-1, -2)) * scale
        positions = mx.arange(key_start, stop)[None, None, :]
        queries = mx.arange(start, stop)[None, :, None]
        mask = (positions <= queries) & (positions >= queries - window + 1)
        scores = mx.where(mask, scores, -mx.inf)
        outputs.append(mx.softmax(scores, axis=-1) @ v_chunk)
    return mx.concatenate(outputs, axis=1)


def run(length, dim, window, chunk, backward):
    mx.random.seed(7)
    q = mx.random.normal((1, length, dim), dtype=mx.float32)
    k = mx.random.normal((1, length, dim), dtype=mx.float32)
    v = mx.random.normal((1, length, dim), dtype=mx.float32)
    scale = dim ** -0.5

    dense_fn = lambda q, k, v: dense_attention(q, k, v, scale).sum()
    band_fn = lambda q, k, v: sliding_attention(q, k, v, scale, window, chunk).sum()
    if backward:
        dense_fn = mx.value_and_grad(dense_fn, argnums=(0, 1, 2))
        band_fn = mx.value_and_grad(band_fn, argnums=(0, 1, 2))

    def measure(fn):
        mx.clear_cache()
        mx.reset_peak_memory()
        start = perf_counter()
        result = fn(q, k, v)
        mx.eval(result)
        elapsed = perf_counter() - start
        return elapsed, mx.get_peak_memory(), result

    dense_time, dense_peak, dense_result = measure(dense_fn)
    band_time, band_peak, band_result = measure(band_fn)
    mx.reset_peak_memory()
    fused_start = perf_counter()
    fused_out = fused_sliding_attention(q, k, v, scale, window)
    mx.eval(fused_out)
    fused_time = perf_counter() - fused_start
    fused_peak = mx.get_peak_memory()

    # Compare forward values separately because backward returns gradients.
    dense_out = dense_attention(q, k, v, scale)
    band_out = sliding_attention(q, k, v, scale, window, chunk)
    mx.eval(dense_out, band_out)
    # The dense reference is masked to the same local window for comparison.
    masked_dense = sliding_attention(q, k, v, scale, window, length)
    mx.eval(masked_dense)
    error = mx.max(mx.abs(masked_dense - band_out)).item()
    fused_error = mx.max(mx.abs(masked_dense - fused_out)).item()
    return dict(length=length, dim=dim, window=window, chunk=chunk,
                backward=backward, dense_seconds=dense_time,
                banded_seconds=band_time, dense_peak_bytes=int(dense_peak),
                banded_peak_bytes=int(band_peak),
                memory_ratio=dense_peak / max(1, band_peak),
                fused_seconds=fused_time, fused_peak_bytes=int(fused_peak),
                fused_memory_ratio=dense_peak / max(1, fused_peak),
                max_forward_error=float(error),
                max_fused_error=float(fused_error))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--out", type=str)
    args = parser.parse_args()
    result = run(args.length, args.dim, args.window, args.chunk, args.backward)
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")


if __name__ == "__main__":
    main()
