#!/bin/sh
set -eu
export HF_HUB_OFFLINE=1
python=runs/fwem/mlx/bin/python
out=${1:-runs/fwem/demo}
mkdir -p "$(dirname "$out")"
mkdir "$out"
set -- "Where was the backup calibration key for Observatory Delta moved?" \
       "According to the field log, what is the radio beacon's new call sign? Answer in a few words." \
       "Where is the spare telescope lens stored?" \
       "What color is Project Kestrel's telescope?"
"$python" -m memory ask "$@" > "$out/blind.jsonl"
for name in example swapped; do
    "$python" -m memory write "memory/$name.txt" "$out/$name.safetensors" > "$out/$name.json"
    "$python" -m memory ask --store "$out/$name.safetensors" "$@" > "$out/$name.jsonl"
    cat "$out/$name.json" "$out/$name.jsonl"
done
