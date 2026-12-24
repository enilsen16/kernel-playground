"""Prototype query-owned sliding-attention dK/dV backward schedule.

One threadgroup owns a 32-row query tile. It computes each row's softmax and
the dK/dV contributions for that tile's local key range, writing a partial
gradient plane. MLX reduces the query-tile planes after the kernel. This is a
reference schedule for comparing query ownership with the key-owned kernels.
"""
import argparse
from time import perf_counter

import mlx.core as mx


def query_owned_dkv(q, k, v, grad, scale, window, qtile=32, lanes_per_key=1):
    length, dim = q.shape[1], q.shape[2]
    if qtile != 32 or dim % 8 != 0 or window > 128:
        raise ValueError("prototype requires qtile=32, dim divisible by 8, window <= 128")
    source = f"""
        #include <metal_simdgroup_matrix>
        uint tid=thread_position_in_threadgroup.x; uint tile_id=thread_position_in_grid.x/256u;
        uint lane=tid%{lanes_per_key}u; uint qb=tile_id*32u;
        uint key_start=qb+1u>{window}u?qb+1u-{window}u:0u;
        uint key_end=min(qb+32u,{length}u); uint key=key_start+tid/{lanes_per_key}u;
        threadgroup float qt[32u*{dim}u]; threadgroup float kt[8u*32u];
        threadgroup float st[32u*32u]; threadgroup float denom[32u]; threadgroup float row_mean[32u];
        for(uint x=tid;x<32u*{dim}u;x+=256u){{uint r=x/{dim}u;uint d=x%{dim}u;uint i=qb+r;qt[x]=i<{length}u?q[i*{dim}u+d]:0.0f;}}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid<32u){{
            uint i=qb+tid; float dsum=0.0f; float mean=0.0f;
            if(i<{length}u){{uint first=i+1u>{window}u?i+1u-{window}u:0u;
                for(uint j=first;j<=i;++j){{float s=0.0f;for(uint z=0u;z<{dim}u;++z)s+=q[i*{dim}u+z]*k[j*{dim}u+z];dsum+=metal::exp(s*{scale}f);}}
                for(uint j=first;j<=i;++j){{float s=0.0f;for(uint z=0u;z<{dim}u;++z)s+=q[i*{dim}u+z]*k[j*{dim}u+z];float p=metal::exp(s*{scale}f)/dsum;float dp=0.0f;for(uint z=0u;z<{dim}u;++z)dp+=grad[i*{dim}u+z]*v[j*{dim}u+z];mean+=p*dp;}}
            }} denom[tid]=dsum;row_mean[tid]=mean;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint bs=key_start;bs<key_end;bs+=32u){{
            simdgroup_matrix<float,8,8> a[4][4];
            if(tid<32u)for(uint i=0u;i<4u;++i)for(uint j=0u;j<4u;++j)a[i][j]=simdgroup_matrix<float,8,8>(0.0f);
            for(uint kk=0u;kk<{dim}u;kk+=8u){{
                for(uint x=tid;x<8u*32u;x+=256u){{uint d=x/32u;uint r=x%32u;uint gr=bs+r;kt[x]=gr<{length}u?k[gr*{dim}u+kk+d]:0.0f;}}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if(tid<32u){{simdgroup_matrix<float,8,8> kf[4];simdgroup_matrix<float,8,8> qf[4];for(uint j=0u;j<4u;++j)simdgroup_load(kf[j],&kt[j*8u],32u,false);for(uint i=0u;i<4u;++i)simdgroup_load(qf[i],&qt[i*8u*{dim}u+kk],{dim}u);for(uint i=0u;i<4u;++i)for(uint j=0u;j<4u;++j)simdgroup_multiply_accumulate(a[i][j],qf[i],kf[j],a[i][j]);}}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            if(tid<32u)for(uint i=0u;i<4u;++i)for(uint j=0u;j<4u;++j)simdgroup_store(a[i][j],&st[i*8u*32u+j*8u],32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(key<{length}u && key>=bs && key<bs+32u){{
                for(uint col=lane;col<{dim}u;col+={lanes_per_key}u){{float acc_dk=0.0f;float acc_dv=0.0f;uint qend=min(qb+32u,{length}u);for(uint i=qb;i<qend;++i){{uint first=i+1u>{window}u?i+1u-{window}u:0u;if(key<first||key>i)continue;float p=metal::exp(st[(i-qb)*32u+key-bs]*{scale}f)/denom[i-qb];acc_dv+=p*grad[i*{dim}u+col];float dp=0.0f;for(uint z=0u;z<{dim}u;++z)dp+=grad[i*{dim}u+z]*v[key*{dim}u+z];acc_dk+=p*(dp-row_mean[i-qb])*q[i*{dim}u+col]*{scale}f;}}uint out_idx=tile_id*{length}u*{dim}u+key*{dim}u+col;dk_partial[out_idx]=acc_dk;dv_partial[out_idx]=acc_dv;}}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"query_owned_dkv_{length}_{dim}_{window}",
        input_names=["q", "k", "v", "grad"],
        output_names=["dk_partial", "dv_partial"],
        source=source, compile_options={"math_mode": "fast"})
    tiles=(length+31)//32
    dk, dv = kernel(
        inputs=[q.reshape(-1), k.reshape(-1), v.reshape(-1), grad.reshape(-1)],
        grid=(tiles*256,1,1), threadgroup=(256,1,1),
        output_shapes=[(tiles,length,dim),(tiles,length,dim)],
        output_dtypes=[q.dtype,q.dtype])
    # Partial planes are disjoint by query tile and reduce without atomics.
    return mx.sum(dk, axis=0)[None,:,:], mx.sum(dv, axis=0)[None,:,:]


def query_owned_dkv_scalar(q, k, v, grad, scale, window, qtile=32, lanes_per_key=1):
    length, dim = q.shape[1], q.shape[2]
    if qtile != 32 or dim % 8 != 0 or window > 128:
        raise ValueError("prototype requires qtile=32, dim divisible by 8, window <= 128")
    source = f"""
        uint tid=thread_position_in_threadgroup.x;
        uint tile_id=thread_position_in_grid.x/256u;
        uint lane=tid%{lanes_per_key}u;
        uint qb=tile_id*32u;
        uint key_start=qb+1u>{window}u?qb+1u-{window}u:0u;
        uint key=key_start+tid/{lanes_per_key}u;
        threadgroup float denom[32u];
        threadgroup float row_mean[32u];
        if(tid<32u){{
            uint i=qb+tid; float dsum=0.0f; float mean=0.0f;
            if(i<{length}u){{
                uint first=i+1u>{window}u?i+1u-{window}u:0u;
                for(uint j=first;j<=i;++j){{
                    float s=0.0f;
                    for(uint z=0u;z<{dim}u;++z)s+=q[i*{dim}u+z]*k[j*{dim}u+z];
                    dsum+=metal::exp(s*{scale}f);
                }}
                for(uint j=first;j<=i;++j){{
                    float s=0.0f;
                    for(uint z=0u;z<{dim}u;++z)s+=q[i*{dim}u+z]*k[j*{dim}u+z];
                    float p=metal::exp(s*{scale}f)/dsum; float dp=0.0f;
                    for(uint z=0u;z<{dim}u;++z)dp+=grad[i*{dim}u+z]*v[j*{dim}u+z];
                    mean+=p*dp;
                }}
            }}
            denom[tid]=dsum; row_mean[tid]=mean;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(key<{length}u){{
            for(uint col=lane;col<{dim}u;col+={lanes_per_key}u){{
                float acc_dk=0.0f; float acc_dv=0.0f;
                uint qend=min(qb+32u,{length}u);
                for(uint i=qb;i<qend;++i){{
                    uint first=i+1u>{window}u?i+1u-{window}u:0u;
                    if(key<first||key>i)continue;
                    float s=0.0f;
                    for(uint z=0u;z<{dim}u;++z)s+=q[i*{dim}u+z]*k[key*{dim}u+z];
                    float p=metal::exp(s*{scale}f)/denom[i-qb];
                    acc_dv+=p*grad[i*{dim}u+col];
                    float dp=0.0f;
                    for(uint z=0u;z<{dim}u;++z)dp+=grad[i*{dim}u+z]*v[key*{dim}u+z];
                    acc_dk+=p*(dp-row_mean[i-qb])*q[i*{dim}u+col]*{scale}f;
                }}
                uint out_idx=tile_id*{length}u*{dim}u+key*{dim}u+col;
                dk_partial[out_idx]=acc_dk; dv_partial[out_idx]=acc_dv;
            }}
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"query_owned_dkv_{length}_{dim}_{window}",
        input_names=["q", "k", "v", "grad"],
        output_names=["dk_partial", "dv_partial"],
        source=source, compile_options={"math_mode": "fast"})
    tiles=(length+31)//32
    dk, dv = kernel(
        inputs=[q.reshape(-1), k.reshape(-1), v.reshape(-1), grad.reshape(-1)],
        grid=(tiles*256,1,1), threadgroup=(256,1,1),
        output_shapes=[(tiles,length,dim),(tiles,length,dim)],
        output_dtypes=[q.dtype,q.dtype])
    # Partial planes are disjoint by query tile and reduce without atomics.
    return mx.sum(dk, axis=0)[None,:,:], mx.sum(dv, axis=0)[None,:,:]


def main():
    p=argparse.ArgumentParser(); p.add_argument('--length',type=int,default=128)
    p.add_argument('--dim',type=int,default=64); p.add_argument('--window',type=int,default=32); p.add_argument('--scalar',action='store_true')
    args=p.parse_args(); mx.random.seed(7)
    q=mx.random.normal((1,args.length,args.dim)); k=mx.random.normal(q.shape)
    v=mx.random.normal(q.shape); grad=mx.random.normal(q.shape); scale=args.dim**-0.5
    def ref(q,k,v):
        s=(q@k.swapaxes(-1,-2))*scale; pos=mx.arange(args.length)[None,None,:]; row=mx.arange(args.length)[None,:,None]
        s=mx.where((pos<=row)&(pos>=row-args.window+1),s,-mx.inf); return mx.softmax(s,axis=-1)@v
    def loss(q,k,v): return (ref(q,k,v)*grad).sum()
    _,g=mx.value_and_grad(loss,argnums=(0,1,2))(q,k,v); mx.eval(g)
    fn=query_owned_dkv_scalar if args.scalar else query_owned_dkv
    dk,dv=fn(q,k,v,grad,scale,args.window); mx.eval(dk,dv)
    err=max(float(mx.max(mx.abs(dk-g[1])).item()),float(mx.max(mx.abs(dv-g[2])).item()))
    t=perf_counter()
    for _ in range(3):
        dk,dv=fn(q,k,v,grad,scale,args.window); mx.eval(dk,dv)
    print({'length':args.length,'dim':args.dim,'window':args.window,'max_error':err,'seconds':(perf_counter()-t)/3})


if __name__=='__main__': main()
