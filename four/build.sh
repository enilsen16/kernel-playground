#!/bin/sh
set -eu
clang -O3 -mcpu=apple-m1 -Wall -fobjc-arc -framework Foundation -framework CoreML \
    -framework CoreVideo -framework Metal -framework MetalPerformanceShaders -lIOReport "$(dirname "$0")/bench.m" -o "$1/bench"
