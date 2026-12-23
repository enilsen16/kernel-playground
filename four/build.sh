#!/bin/sh
set -eu
N=${N:-1024}
clang -O3 -mcpu=apple-m1 -DN=$N -Wall -fobjc-arc -framework Foundation -framework CoreML \
    -framework CoreVideo -framework Metal -framework MetalPerformanceShaders -lIOReport "$(dirname "$0")/bench.m" -o "$1/bench"
