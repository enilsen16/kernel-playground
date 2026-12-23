"""Validate a 32x32 QK score tile using Metal simdgroup matrices."""
import argparse
import json
from time import perf_counter
import mlx.core as mx


def score_tile(q, k, dim):
    header = "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;"
    source = f"""
        uint tid=thread_position_in_threadgroup.x;
        threadgroup float qt[32*{dim}]; threadgroup float kt[{dim}*32];
        for(uint x=tid;x<32u*{dim}u;x+=32u){{uint r=x/{dim}u;uint d=x%{dim}u;qt[x]=q[r*{dim}u+d];}}
        for(uint x=tid;x<{dim}u*32u;x+=32u){{uint d=x/32u;uint c=x%32u;kt[x]=k[c*{dim}u+d];}}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> acc[4][4];
        for(uint i=0;i<4u;++i)for(uint j=0;j<4u;++j)acc[i][j]=simdgroup_matrix<float,8,8>(0.0f);
        for(uint kk=0;kk<{dim}u;kk+=8u){{
          simdgroup_matrix<float,8,8> kf[4]; simdgroup_matrix<float,8,8> qf[4];
          for(uint j=0;j<4u;++j)simdgroup_load(kf[j],&kt[kk*32u+j*8u],32u,false);
          for(uint i=0;i<4u;++i)simdgroup_load(qf[i],&qt[(i*8u)*{dim}u+kk],{dim}u);
          for(uint i=0;i<4u;++i)for(uint j=0;j<4u;++j)simdgroup_multiply_accumulate(acc[i][j],qf[i],kf[j],acc[i][j]);
        }}
        for(uint i=0;i<4u;++i)for(uint j=0;j<4u;++j)simdgroup_store(acc[i][j],&out[(i*8u)*32u+j*8u],32u);
    """
    kernel=mx.fast.metal_kernel(name=f"qk_tile_{dim}",input_names=["q","k"],output_names=["out"],header=header,source=source)
    return kernel(inputs=[q.reshape(-1),k.reshape(-1)],grid=(32,1,1),threadgroup=(32,1,1),output_shapes=[(32,32)],output_dtypes=[q.dtype])[0]


def main():
    p=argparse.ArgumentParser();p.add_argument('--dim',type=int,default=64);args=p.parse_args()
    q=mx.random.normal((32,args.dim));k=mx.random.normal((32,args.dim));mx.eval(q,k)
    t=perf_counter();out=score_tile(q,k,args.dim);mx.eval(out);elapsed=perf_counter()-t
    ref=q@k.T;mx.eval(ref);err=mx.max(mx.abs(out-ref)).item()
    print(json.dumps({'dim':args.dim,'seconds':elapsed,'max_error':float(err)},indent=2))

if __name__=='__main__':main()
