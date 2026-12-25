#!/usr/bin/env bash
# Driver for the DGX Spark(s). Usage:
#   ./run.sh build                 build the container image
#   ./run.sh prepare [variant|all] download the official checkpoint, slice the student(s)   (default: main)
#   ./run.sh preflight             one forward + backward on the main student, report memory/timing
#   ./run.sh teacher               dense-teacher pass, once; copy work/teacher/ to any other Spark
#   ./run.sh train <variant>       train + evaluate one variant (needs work/teacher/)
#   ./run.sh queue [variants...]   teacher (if missing) then each variant in turn   (default: all, priority order)
#   ./run.sh results               pack logs + summaries + adapters into results-<host>.tar.gz
# Variants, in priority order: main norouter energy90 freq92_5 main_1k
# Extra arguments after `train <variant>` are passed to recovery.py (e.g. --epochs 1).
set -euo pipefail
cd "$(dirname "$0")"

IMAGE=${IMAGE:-inkling-recovery:latest}
WORK=${WORK:-$PWD/work}                  # models, caches and runs (~100 GB free for one variant, +20 GB per extra mask)
HF_HOME_DIR=${HF_HOME_DIR:-$HOME/.cache/huggingface}
ALL_VARIANTS=(main norouter energy90 freq92_5 main_1k)
mkdir -p "$WORK/logs" "$HF_HOME_DIR"

# variant -> mask file (in data/) and extra recovery.py flags
mask_of() { case "$1" in main|norouter|main_1k) echo frequency90 ;; energy90) echo energy90 ;; freq92_5) echo frequency92_5 ;;
            *) echo "unknown variant '$1' (choose: ${ALL_VARIANTS[*]})" >&2; exit 1 ;; esac; }
flags_of() { case "$1" in
  norouter) echo --no-router ;;
  # 4x the OpenFrontier rows for 1 epoch = about the same number of steps as main's 3 epochs,
  # so main vs main_1k isolates data diversity rather than compute.
  main_1k)  echo --calibration data/calibration_mixed64.jsonl --calibration data/openfrontier_train1024.jsonl --epochs 1 ;;
  *) echo ;; esac; }
student_of() { echo "/work/students/$(mask_of "$1")"; }

in_container() {
  docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$PWD":/bundle -v "$WORK":/work -v "$HF_HOME_DIR":/root/.cache/huggingface \
    ${HF_TOKEN:+-e HF_TOKEN} -w /bundle "$IMAGE" "$@"
}

prepare() {  # slice the student for a variant unless it already exists
  local mask; mask=$(mask_of "$1")
  if [[ -f "$WORK/students/$mask/pruning_manifest.json" ]]; then echo "student $mask already prepared"; return; fi
  in_container python slice_checkpoint.py --source thinkingmachines/Inkling-2-Mini \
    --mask "data/mask_$mask.json" --out "/work/students/$mask" --verify 2>&1 | tee "$WORK/logs/prepare-$mask.log"
}

teacher() {
  if [[ -f "$WORK/teacher/teacher_cache.pt" ]]; then echo "teacher cache present"; return; fi
  prepare main
  in_container python recovery.py teacher --student "$(student_of main)" --teacher-dir /work/teacher \
    --run-dir /work/teacher 2>&1 | tee "$WORK/logs/teacher.log"
}

train() {
  local variant=$1; shift
  mask_of "$variant" >/dev/null
  prepare main      # the teacher pass reads the release checkpoint downloaded by this step
  prepare "$variant"
  # Incremental teacher pass: a no-op when work/teacher/ already covers this variant's rows
  # (copied from another Spark or computed earlier); otherwise computes only the missing rows.
  # shellcheck disable=SC2046
  in_container python recovery.py teacher --student "$(student_of main)" --teacher-dir /work/teacher \
    --run-dir /work/teacher $(flags_of "$variant") 2>&1 | tee -a "$WORK/logs/teacher.log"
  # shellcheck disable=SC2046
  in_container python recovery.py train --student "$(student_of "$variant")" --teacher-dir /work/teacher \
    --run-dir "/work/runs/$variant" $(flags_of "$variant") "$@" 2>&1 | tee -a "$WORK/logs/train-$variant.log"
  in_container python recovery.py eval --student "$(student_of "$variant")" --teacher-dir /work/teacher \
    --run-dir "/work/runs/$variant" 2>&1 | tee -a "$WORK/logs/train-$variant.log"
}

stage=${1:-}; shift || true
case "$stage" in
  build)     docker build -t "$IMAGE" . ;;
  prepare)   if [[ "${1:-main}" == all ]]; then for v in "${ALL_VARIANTS[@]}"; do prepare "$v"; done; else prepare "${1:-main}"; fi ;;
  preflight) prepare main
             in_container python recovery.py preflight --student "$(student_of main)" --run-dir /work/runs/main "$@" \
               2>&1 | tee "$WORK/logs/preflight.log" ;;
  teacher)   teacher ;;
  train)     [[ $# -ge 1 ]] || { echo "usage: ./run.sh train <variant> [recovery.py args]" >&2; exit 1; }
             train "$@" ;;
  queue)     teacher
             variants=("$@"); [[ ${#variants[@]} -gt 0 ]] || variants=("${ALL_VARIANTS[@]}")
             for v in "${variants[@]}"; do
               if [[ -f "$WORK/runs/$v/summary.json" ]]; then echo "== $v already done"; continue; fi
               echo "== variant $v"; train "$v"
             done ;;
  results)   out="results-$(hostname -s).tar.gz"
             tar -czf "$out" -C "$WORK" $(cd "$WORK" && ls -d logs students/*/pruning_manifest.json teacher/eval_dense.json \
               runs/*/preflight.json runs/*/summary.json runs/*/eval_student.json runs/*/train/train_log.json \
               runs/*/train/final 2>/dev/null)
             echo "wrote $PWD/$out"; ls -lh "$out" ;;
  *)         sed -n '2,11p' "$0"; exit 1 ;;
esac
