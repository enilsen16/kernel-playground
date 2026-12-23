#!/bin/sh
set -eu
out=${1:-results/shape-calibration}
mkdir -p "$out"
clang -O3 -mcpu=apple-m1 -fobjc-arc -framework Foundation -framework Accelerate -framework Metal -framework MetalPerformanceShaders -lIOReport four/rectangular_compare.m -o "$out/compare"
echo 'family,M,K,N,accelerate_s,gpu_s,amx1_s,amx2_s,amx4_s,error,cpu_energy_j,gpu_energy_j' > "$out/results.csv"
for item in 'qkv 1 4096 4096' 'qkv 32 4096 4096' 'qkv 128 4096 4096' 'qkv 512 4096 4096' \
            'mlp_up 1 4096 11008' 'mlp_up 32 4096 11008' 'mlp_up 128 4096 11008' 'mlp_up 512 4096 11008' \
            'mlp_down 1 11008 4096' 'mlp_down 32 11008 4096' 'mlp_down 128 11008 4096' 'mlp_down 512 11008 4096'; do
    set -- $item
    "$out/compare" "$2" "$3" "$4" | tail -1 | sed "s/^/$1,/" >> "$out/results.csv"
done
