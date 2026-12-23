#!/bin/sh
# Use a new output folder so previous measurements are preserved.
set -eu
case "${2:-}" in
    optimized) batch=8 ;;
    diagnose|sweep|long|quick|"") batch=1 ;;
    *) echo "Expected optimized, diagnose or no mode" >&2; exit 1 ;;
esac
src=$(cd "$(dirname "$0")" && pwd)
mkdir "${1:?usage: sh four/run.sh NEW_DIRECTORY}"
out=$(cd "$1" && pwd)
size=${3:-1024}
block=${4:-32}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 -m venv "$work/venv"
"$work/venv/bin/python" -m pip install 'numpy==1.26.4' 'coremltools==8.3.0' 'protobuf==4.25.8'
"$work/venv/bin/python" "$src/model.py" "$work" 1 "$batch" "$size"
(cd "$work" && N="$size" BLOCK="$block" sh "$src/build.sh" "$work")
if [ "${2:-}" = diagnose ]; then
    (cd "$work" && ./bench diagnose) > "$out/base.csv"
    for n in 4 8; do
        mkdir "$work/deep$n" "$work/batch$n"
        "$work/venv/bin/python" "$src/model.py" "$work/deep$n" "$n"
        "$work/venv/bin/python" "$src/model.py" "$work/batch$n" 1 "$n"
    done
    for model in deep4 deep8 batch4 batch8; do
        (cd "$work/$model" && ../bench depth) > "$out/$model.csv"
    done
    (cd "$work" && ./bench shared) > "$out/shared1.csv"
    (cd "$work/batch8" && ../bench shared) > "$out/shared8.csv"
    (cd "$work/batch8" && ../bench shared) > "$out/repeat-shared8.csv"
    (cd "$work/batch8" && ../bench depth) > "$out/repeat-batch8.csv"
    (cd "$work" && ./bench depth) > "$out/repeat-base.csv"
    python3 "$src/analyze_ane.py" "$out" > "$out/summary.csv"
    exit
fi
(cd "$work" && ./bench ${2:+"$2"}) > "$out/trials.csv" 2> "$out/run.log"
if [ "${2:-}" = quick ] || [ "${2:-}" = long ]; then
    cp "$out/trials.csv" "$out/summary.csv"
else
    python3 "$src/summarize.py" "$out/trials.csv" > "$out/summary.csv"
fi
