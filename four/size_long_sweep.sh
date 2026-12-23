#!/bin/sh
set -eu
out=${1:?usage: sh four/size_long_sweep.sh OUTPUT_DIR}
mkdir -p "$out"
for n in 256 512 1024 2048; do
    sh "$(dirname "$0")/run.sh" "$out/n$n" long "$n"
done
