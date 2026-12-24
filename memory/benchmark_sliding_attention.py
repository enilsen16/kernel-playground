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
    if dim % 8 != 0:
        raise ValueError("fused backward dV requires head dimension divisible by 8")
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
        #include <metal_simdgroup_matrix>
        uint tid=thread_position_in_threadgroup.x;
        uint tile_id=thread_position_in_grid.x/256u;
        uint lane=tid%8u; uint key_off=tid/8u; uint key=tile_id*32u+key_off;
        if(key>={length}u)return;
        threadgroup float qt[32u*8u]; threadgroup float kt[8u*32u];
        threadgroup float st[32u*32u]; threadgroup float denom[32u];
        threadgroup float row_mean[32u];
        for(uint qb=0u;qb<{length}u;qb+=32u){{
            simdgroup_matrix<float,8,8> a[4][4];
            if(tid<32u)for(uint i=0u;i<4u;++i)for(uint j=0u;j<4u;++j)a[i][j]=simdgroup_matrix<float,8,8>(0.0f);
            for(uint kk=0u;kk<{dim}u;kk+=8u){{
                for(uint x=tid;x<32u*8u;x+=256u){{uint r=x/8u;uint d=x%8u;uint gr=qb+r;qt[x]=gr<{length}u?q[gr*{dim}u+kk+d]:0.0f;}}
                for(uint x=tid;x<8u*32u;x+=256u){{uint d=x/32u;uint r=x%32u;uint gr=tile_id*32u+r;kt[x]=gr<{length}u?k[gr*{dim}u+kk+d]:0.0f;}}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if(tid<32u){{simdgroup_matrix<float,8,8> kf[4];simdgroup_matrix<float,8,8> qf[4];for(uint j=0u;j<4u;++j)simdgroup_load(kf[j],&kt[j*8u],32u,false);for(uint i=0u;i<4u;++i)simdgroup_load(qf[i],&qt[i*8u*8u],8u);for(uint i=0u;i<4u;++i)for(uint j=0u;j<4u;++j)simdgroup_multiply_accumulate(a[i][j],qf[i],kf[j],a[i][j]);}}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            if(tid<32u)for(uint i=0u;i<4u;++i)for(uint j=0u;j<4u;++j)simdgroup_store(a[i][j],&st[i*8u*32u+j*8u],32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(tid<32u){{
                uint i=qb+tid; float dsum=0.0f; float mean=0.0f;
                if(i<{length}u){{uint first=i+1u>{window}u?i+1u-{window}u:0u;
                    for(uint j=first;j<=i;++j){{float s=0.0f;for(uint z=0u;z<{dim}u;++z)s+=q[i*{dim}u+z]*k[j*{dim}u+z];dsum+=metal::exp(s*{scale}f);}}
                    for(uint j=first;j<=i;++j){{float s=0.0f;for(uint z=0u;z<{dim}u;++z)s+=q[i*{dim}u+z]*k[j*{dim}u+z];float p=metal::exp(s*{scale}f)/dsum;float dp=0.0f;for(uint z=0u;z<{dim}u;++z)dp+=grad[i*{dim}u+z]*v[j*{dim}u+z];mean+=p*dp;}}
                }}
                denom[tid]=dsum; row_mean[tid]=mean;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint col=lane;col<{dim}u;col+=8u){{float acc=0.0f;for(uint i=qb;i<min(qb+32u,{length}u);++i){{uint first=i+1u>{window}u?i+1u-{window}u:0u;if(key<first||key>i)continue;float dp=0.0f;for(uint z=0u;z<{dim}u;++z)dp+=grad[i*{dim}u+z]*v[key*{dim}u+z];float p=metal::exp(st[(i-qb)*32u+key_off]*{scale}f)/denom[i-qb];acc+=p*(dp-row_mean[i-qb])*q[i*{dim}u+col]*{scale}f;}}if(qb==0u)out[key*{dim}u+col]=acc;else out[key*{dim}u+col]+=acc;}}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    """
    # One threadgroup owns a 32-row K/V tile and walks every Q tile. The
    # simdgroup score tile replaces repeated scalar QK work, while denominators
    # are computed once per query row and shared by all output lanes.
    dv_source = f"""
        #include <metal_simdgroup_matrix>
        uint tid=thread_position_in_threadgroup.x;
        uint tile_id=thread_position_in_grid.x/256u;
        uint lane=tid%8u; uint key_off=tid/8u; uint key=tile_id*32u+key_off;
        if(key>={length}u)return;
        // Stream the head dimension in 8-wide slices so dim=128 stays below
        // the M1's 32 KB threadgroup-memory limit.
        threadgroup float qt[32u*8u];
        threadgroup float kt[8u*32u];
        threadgroup float st[32u*32u];
        threadgroup float denom[32u];
        for(uint qb=0u;qb<{length}u;qb+=32u){{
            simdgroup_matrix<float,8,8> a[4][4];
            if(tid<32u)for(uint i=0u;i<4u;++i)for(uint j=0u;j<4u;++j)a[i][j]=simdgroup_matrix<float,8,8>(0.0f);
            for(uint kk=0u;kk<{dim}u;kk+=8u){{
                for(uint x=tid;x<32u*8u;x+=256u){{uint r=x/8u;uint d=x%8u;uint gr=qb+r;qt[x]=gr<{length}u?q[gr*{dim}u+kk+d]:0.0f;}}
                for(uint x=tid;x<8u*32u;x+=256u){{uint d=x/32u;uint r=x%32u;uint gr=tile_id*32u+r;kt[x]=gr<{length}u?k[gr*{dim}u+kk+d]:0.0f;}}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if(tid<32u){{
                    simdgroup_matrix<float,8,8> kf[4]; simdgroup_matrix<float,8,8> qf[4];
                    for(uint j=0u;j<4u;++j)simdgroup_load(kf[j],&kt[j*8u],32u,false);
                    for(uint i=0u;i<4u;++i)simdgroup_load(qf[i],&qt[i*8u*8u],8u);
                    for(uint i=0u;i<4u;++i)for(uint j=0u;j<4u;++j)simdgroup_multiply_accumulate(a[i][j],qf[i],kf[j],a[i][j]);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            if(tid<32u)for(uint i=0u;i<4u;++i)for(uint j=0u;j<4u;++j)simdgroup_store(a[i][j],&st[i*8u*32u+j*8u],32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(tid<32u){{
                uint i=qb+tid; float dsum=0.0f;
                if(i<{length}u){{uint first=i+1u>{window}u?i+1u-{window}u:0u;for(uint j=first;j<=i;++j){{float s=0.0f;for(uint z=0u;z<{dim}u;++z)s+=q[i*{dim}u+z]*k[j*{dim}u+z];dsum+=metal::exp(s*{scale}f);}}}}
                denom[tid]=dsum;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint col=lane;col<{dim}u;col+=8u){{float acc=0.0f;for(uint i=qb;i<min(qb+32u,{length}u);++i){{uint first=i+1u>{window}u?i+1u-{window}u:0u;if(key<first||key>i)continue;float p=metal::exp(st[(i-qb)*32u+key_off]*{scale}f)/denom[i-qb];acc+=p*grad[i*{dim}u+col];}}if(qb==0u)out[key*{dim}u+col]=acc;else out[key*{dim}u+col]+=acc;}}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    """

    def widen_kv_tile(source):
        """Make one dK/dV group own two adjacent 32-row key tiles."""
        replacements = (
            ("thread_position_in_grid.x/256u", "thread_position_in_grid.x/512u"),
            ("uint tid=thread_position_in_threadgroup.x;", "uint tid=thread_position_in_threadgroup.x; uint sg=tid/32u;"),
            ("key=tile_id*32u", "key=tile_id*64u"),
            ("kt[8u*32u]", "kt[8u*64u]"),
            ("st[32u*32u]", "st[32u*64u]"),
            ("x<8u*32u", "x<8u*64u"),
            ("x/32u", "x/64u"),
            ("x%32u", "x%64u"),
            ("tile_id*32u+r", "tile_id*64u+r"),
            ("x+=256u", "x+=512u"),
            ("if(tid<32u)for(uint i=0u;i<4u;++i)for(uint j=0u;j<4u;++j)a[i][j]=", "if(tid<64u)for(uint i=0u;i<4u;++i)for(uint j=0u;j<4u;++j)a[i][j]="),
            ("if(tid<32u){simdgroup_matrix<float,8,8> kf[4];", "if(tid<64u){simdgroup_matrix<float,8,8> kf[4];"),
            ("if(tid<32u){\n                    simdgroup_matrix<float,8,8> kf[4];", "if(tid<64u){\n                    simdgroup_matrix<float,8,8> kf[4];"),
            ("&kt[j*8u],32u,false", "&kt[j*8u],64u,false"),
            ("&kt[j*8u],64u,false", "&kt[sg*32u+j*8u],64u,false"),
            ("if(tid<32u)for(uint i=0u;i<4u;++i)for(uint j=0u;j<4u;++j)simdgroup_store", "if(tid<64u)for(uint i=0u;i<4u;++i)for(uint j=0u;j<4u;++j)simdgroup_store"),
            ("&st[i*8u*32u+j*8u],32u", "&st[i*8u*64u+sg*32u+j*8u],64u"),
            ("&st[i*8u*64u+j*8u],64u", "&st[i*8u*64u+sg*32u+j*8u],64u"),
            ("(i-qb)*32u+key_off", "(i-qb)*64u+key_off"),
        )
        for old, new in replacements:
            source = source.replace(old, new)
        return source

    # The wider ownership unit is an experiment. It helps mid-sized long
    # sequences, while 512-thread groups lose occupancy at the smallest and
    # largest lengths tested so far.
    overlap_enabled = 768 <= length < 1536

    def launch(name, source):
        if overlap_enabled and (name.startswith("sliding_dk") or name.startswith("sliding_dv")):
            source = widen_kv_tile(source)
        kernel = mx.fast.metal_kernel(name=name, input_names=["q", "k", "v", "grad"], output_names=["out"], source=source.replace("do[", "grad["), compile_options={"math_mode": "fast"})
        group = dim if name.startswith("sliding_dq") else (512 if overlap_enabled else 256)
        grid = (length * dim, 1, 1) if name.startswith("sliding_dq") else (
            ((length + (63 if overlap_enabled else 31)) // (64 if overlap_enabled else 32)) * group,
            1, 1)
        return kernel(inputs=[q.reshape(-1), k.reshape(-1), v.reshape(-1), do.reshape(-1)], grid=grid, threadgroup=(group,1,1), output_shapes=[q.shape], output_dtypes=[q.dtype])[0]
    suffix = "_m64" if overlap_enabled else "_m32"
    return launch(f"sliding_dq_{length}_{dim}_{window}{suffix}", dq_source), launch(f"sliding_dk_{length}_{dim}_{window}{suffix}", dk_source), launch(f"sliding_dv_{length}_{dim}_{window}{suffix}", dv_source)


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
