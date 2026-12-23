#!/bin/sh
set -eu
N=${N:-1024}
BLOCK=${BLOCK:-32}
clang -O3 -mcpu=apple-m1 -DN=$N -DBLOCK=$BLOCK -Wall -fobjc-arc -framework Foundation -framework CoreML \
    -framework CoreVideo -framework Metal -framework MetalPerformanceShaders -lIOReport "$(dirname "$0")/bench.m" -o "$1/bench"
