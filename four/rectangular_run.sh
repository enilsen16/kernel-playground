#!/bin/sh
set -eu
out=${1:-results/transformer-rectangular}
mkdir -p "$out"
clang -O3 -mcpu=apple-m1 -fobjc-arc -framework Foundation -framework Accelerate -framework Metal -framework MetalPerformanceShaders four/rectangular_compare.m -o "$out/compare"
echo 'M,K,N,accelerate_s,gpu_s,amx_s,error,accelerate_GFLOP_s,gpu_GFLOP_s,amx_GFLOP_s' > "$out/results.csv"
for shape in '1024 4096 1024' '4096 4096 4096' '4096 11008 4096' '11008 4096 4096'; do
    "$out/compare" $shape >> "$out/results.csv"
done
