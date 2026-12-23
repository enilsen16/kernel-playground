#!/bin/sh
set -eu
out=${1:-results/transformer-decode}
mkdir -p "$out"
clang -O3 -mcpu=apple-m1 -fobjc-arc -framework Foundation -framework Accelerate -framework Metal -framework MetalPerformanceShaders -lIOReport four/rectangular_compare.m -o "$out/compare"
echo 'M,K,N,accelerate_s,gpu_s,amx1_s,amx2_s,amx4_s,error,cpu_energy_j,gpu_energy_j' > "$out/results.csv"
for shape in '1 4096 11008' '8 4096 11008' '16 4096 11008' '32 4096 11008' '64 4096 11008' '128 4096 11008' '256 4096 11008' '512 4096 11008' '1024 4096 11008'; do
    "$out/compare" $shape | tail -1 >> "$out/results.csv"
done
