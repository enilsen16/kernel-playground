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
        uint tid = thread_position_in_threadgroup.x;
        uint row = thread_position_in_grid.x / {dim};
        uint col = tid;
        if (row >= {length}u) return;
        uint first = row + 1 > {window}u ? row + 1 - {window}u : 0u;
        threadgroup float shared_scores[{window}];
        threadgroup float shared_stats[8];
        for (uint key = first + tid; key <= row; key += {dim}u) {{ float score=0.0f; for(uint d=0;d<{dim}u;++d) score += q[row*{dim}u+d]*k[key*{dim}u+d]; shared_scores[key-first]=score*{scale}f; }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint simd = tid / 32u;
        float local_max = -INFINITY;
        for (uint key=first+tid; key<=row; key+={dim}u) local_max=max(local_max,shared_scores[key-first]);
        local_max = simd_max(local_max);
        if ((tid % 32u) == 0u) shared_stats[simd] = local_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {{ float m=-INFINITY; uint groups=({dim}u+31u)/32u; for(uint g=0;g<groups;++g)m=max(m,shared_stats[g]); shared_stats[2]=m; }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float local_sum=0.0f;
        for (uint key=first+tid; key<=row; key+={dim}u) local_sum+=metal::exp(shared_scores[key-first]-shared_stats[2]);
        local_sum = simd_sum(local_sum);
        if ((tid % 32u) == 0u) shared_stats[4+simd] = local_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {{ float s=0.0f; uint groups=({dim}u+31u)/32u; for(uint g=0;g<groups;++g)s+=shared_stats[4+g]; shared_stats[6]=s; }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float value = 0.0f;
        for (uint key = first; key <= row; ++key) {{
            value += metal::exp(shared_scores[key-first]-shared_stats[2]) / shared_stats[6] * v[key*{dim}u+col];
        }}
        out[row*{dim}u+col] = value;
    """
    kernel = mx.fast.metal_kernel(
        name=f"sliding_attention_{length}_{dim}_{window}",
        input_names=["q", "k", "v"], output_names=["out"], source=source,
        compile_options={"math_mode": "fast"})
    return kernel(inputs=[q.reshape(-1), k.reshape(-1), v.reshape(-1)],
                  grid=(length * dim, 1, 1), threadgroup=(dim, 1, 1),
                  output_shapes=[q.shape], output_dtypes=[q.dtype])[0]


def _metal_gradients(q, k, v, do, scale, window):
    length, dim = q.shape[1], q.shape[2]
    common = f"""
        uint index = thread_position_in_grid.x;
        uint row = index / {dim};
        uint col = index % {dim};
        uint first = row + 1 > {window}u ? row + 1 - {window}u : 0u;
    """
    dq_source = f"""
        uint tid=thread_position_in_threadgroup.x; uint row=thread_position_in_grid.x/{dim}; uint col=tid; if(row>={length}u)return;
        uint first=row+1>{window}u?row+1-{window}u:0u; threadgroup float scores[{window}]; threadgroup float stats[2];
        for(uint j=first+tid;j<=row;j+={dim}u){{float s=0.0f;for(uint z=0;z<{dim}u;++z)s+=q[row*{dim}u+z]*k[j*{dim}u+z];scores[j-first]=s*{scale}f;}}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid==0){{float m=-INFINITY;for(uint j=first;j<=row;++j)m=max(m,scores[j-first]);float d=0.0f;for(uint j=first;j<=row;++j)d+=metal::exp(scores[j-first]-m);stats[0]=m;stats[1]=d;}}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean=0.0f;for(uint j=first;j<=row;++j){{float p=metal::exp(scores[j-first]-stats[0])/stats[1];float dp=0.0f;for(uint z=0;z<{dim}u;++z)dp+=grad[row*{dim}u+z]*v[j*{dim}u+z];mean+=p*dp;}}
        float value=0.0f;for(uint j=first;j<=row;++j){{float p=metal::exp(scores[j-first]-stats[0])/stats[1];float dp=0.0f;for(uint z=0;z<{dim}u;++z)dp+=grad[row*{dim}u+z]*v[j*{dim}u+z];value+=p*(dp-mean)*k[j*{dim}u+col];}} out[row*{dim}u+col]=value*{scale}f;
    """
    dk_source = f"""
        uint index=thread_position_in_grid.x; uint row=index/{dim}; uint col=index%{dim}; if(row>={length}u)return;
        uint last=min({length}u-1,row+{window}-1); float value=0.0f;
        for(uint i=row;i<=last;++i){{ uint first=i+1>{window}u?i+1-{window}u:0u; float denom=0.0f; for(uint j=first;j<=i;++j){{float s=0.0f;for(uint z=0;z<{dim}u;++z)s+=q[i*{dim}u+z]*k[j*{dim}u+z];denom+=metal::exp(s*{scale}f);}} float mean=0.0f; for(uint j=first;j<=i;++j){{float s=0.0f;for(uint z=0;z<{dim}u;++z)s+=q[i*{dim}u+z]*k[j*{dim}u+z];float p=metal::exp(s*{scale}f)/denom;float dp=0.0f;for(uint z=0;z<{dim}u;++z)dp+=do[i*{dim}u+z]*v[j*{dim}u+z];mean+=p*dp;}} float s=0.0f;for(uint z=0;z<{dim}u;++z)s+=q[i*{dim}u+z]*k[row*{dim}u+z];float p=metal::exp(s*{scale}f)/denom;float dp=0.0f;for(uint z=0;z<{dim}u;++z)dp+=do[i*{dim}u+z]*v[row*{dim}u+z];value+=p*(dp-mean)*q[i*{dim}u+col];}}
        out[index]=value*{scale}f;
    """
    dv_source = f"""
        uint index=thread_position_in_grid.x; uint row=index/{dim}; uint col=index%{dim}; if(row>={length}u)return; uint last=min({length}u-1,row+{window}-1); float value=0.0f;
        for(uint i=row;i<=last;++i){{uint first=i+1>{window}u?i+1-{window}u:0u;float denom=0.0f;for(uint j=first;j<=i;++j){{float s=0.0f;for(uint z=0;z<{dim}u;++z)s+=q[i*{dim}u+z]*k[j*{dim}u+z];denom+=metal::exp(s*{scale}f);}}float s=0.0f;for(uint z=0;z<{dim}u;++z)s+=q[i*{dim}u+z]*k[row*{dim}u+z];value+=metal::exp(s*{scale}f)/denom*do[i*{dim}u+col];}} out[index]=value;
    """
    def launch(name, source):
        kernel = mx.fast.metal_kernel(name=name, input_names=["q", "k", "v", "grad"], output_names=["out"], source=source.replace("do[", "grad["), compile_options={"math_mode": "fast"})
        group = dim if name.startswith("sliding_dq") else 256
        return kernel(inputs=[q.reshape(-1), k.reshape(-1), v.reshape(-1), do.reshape(-1)], grid=(length*dim,1,1), threadgroup=(group,1,1), output_shapes=[q.shape], output_dtypes=[q.dtype])[0]
    return launch(f"sliding_dq_{length}_{dim}_{window}", dq_source), launch(f"sliding_dk_{length}_{dim}_{window}", dk_source), launch(f"sliding_dv_{length}_{dim}_{window}", dv_source)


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
        @mx.custom_function
        def fused_fn(a, b, c):
            return fused_sliding_attention(a, b, c, scale, window).sum()
        @fused_fn.vjp
        def fused_vjp(primals, cotangent, output):
            a, b, c = primals
            dq, dk, dv = _metal_gradients(a, b, c, mx.ones_like(a), scale, window)
            return dq * cotangent, dk * cotangent, dv * cotangent
        fused_fn_to_measure = fused_fn
    else:
        fused_fn_to_measure = lambda a, b, c: fused_sliding_attention(a, b, c, scale, window).sum()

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
    fused_result = fused_fn_to_measure(q, k, v)
    fused_out = fused_sliding_attention(q, k, v, scale, window)
    if backward:
        fused_result = mx.value_and_grad(fused_fn_to_measure, argnums=(0, 1, 2))(q, k, v)
        mx.eval(fused_result)
        grad_error = max(float(mx.max(mx.abs(band_result[1][i] - fused_result[1][i])).item())
                         for i in range(3))
    else:
        grad_error = None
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
                max_fused_error=float(fused_error),
                max_gradient_error=grad_error)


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
