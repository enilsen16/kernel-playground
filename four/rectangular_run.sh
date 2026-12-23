#!/bin/sh
set -eu
out=${1:-results/transformer-rectangular}
mkdir -p "$out"
clang -O3 -mcpu=apple-m1 -fobjc-arc -framework Foundation -framework Accelerate -framework Metal -framework MetalPerformanceShaders -lIOReport four/rectangular_compare.m -o "$out/compare"
echo 'M,K,N,accelerate_s,gpu_s,amx1_s,amx2_s,amx4_s,error,cpu_energy_j,gpu_energy_j' > "$out/results.csv"
for shape in '1024 4096 1024' '4096 4096 4096' '4096 11008 4096' '11008 4096 4096'; do
    "$out/compare" $shape >> "$out/results.csv"
done
