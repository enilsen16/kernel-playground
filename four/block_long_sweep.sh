#!/bin/sh
set -eu
out=${1:?usage: sh four/block_long_sweep.sh OUTPUT_DIR}
mkdir -p "$out"
for block in 32 64; do
    sh "$(dirname "$0")/run.sh" "$out/b$block" long 1024 "$block"
done
