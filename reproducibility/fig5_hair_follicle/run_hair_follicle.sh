#!/usr/bin/env bash
set -euo pipefail

phase=${1:-all}
case "$phase" in all|prepare|fit|predict|readouts|analyze|report) ;; *) echo 'Usage: run_hair_follicle.sh [all|prepare|fit|predict|readouts|analyze|report]' >&2; exit 2 ;; esac
python_bin=${DYNAST_PYTHON:-python}
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$repo"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg
module=dynast.contrib.hair_follicle
if ! "$python_bin" -c 'import mpmath' >/dev/null 2>&1; then
  archive=$("$python_bin" -c 'from dynast.utils import data_dir; print(data_dir("real", "hair_follicle_organogenesis", "derived", create=False))')
  wheel=$(find "$archive" -path '*/wheels/mpmath-1.3.0-py3-none-any.whl' -print -quit)
  [[ -n "$wheel" ]] || { echo 'Missing mpmath: install it using the Python environment.' >&2; exit 1; }
  export PYTHONPATH="$wheel:$PYTHONPATH"
fi
log_root=$("$python_bin" -c "from ${module}.data import LOG; print(LOG)")
trace="$log_root/replay-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$trace"
exec > >(tee -a "$trace/driver.log") 2>&1

run() { "$python_bin" -um "$module.$1" "${@:2}"; }
stage() { [[ "$phase" == all || "$phase" == "$1" ]]; }
paired() {
  local task=$1 status=0 left right
  if [[ "$task" == vae ]]; then
    CUDA_VISIBLE_DEVICES="${GPU_LEFT:-0}" run vae WT pooled > "$trace/vae_2.log" 2>&1 & left=$!
    CUDA_VISIBLE_DEVICES="${GPU_RIGHT:-1}" run vae KO > "$trace/vae_3.log" 2>&1 & right=$!
  else
    CUDA_VISIBLE_DEVICES="${GPU_LEFT:-0}" run "$task" WT:WT:cell pooled:WT:cell WT:WT:domain > "$trace/${task}_2.log" 2>&1 & left=$!
    CUDA_VISIBLE_DEVICES="${GPU_RIGHT:-1}" run "$task" KO:KO:cell pooled:KO:cell > "$trace/${task}_3.log" 2>&1 & right=$!
  fi
  wait "$left" || status=1; wait "$right" || status=1
  [[ "$status" == 0 ]] || { echo "Failed: $task; see $trace" >&2; return 1; }
}

echo "Phase=$phase; logs=$trace"
if stage prepare; then run data; fi
if stage fit; then paired vae; paired flow; fi
if stage predict; then paired dense; run dense --seal; fi
if stage readouts; then
  children=(); status=0
  for spec in WT:WT:cell KO:KO:cell pooled:WT:cell pooled:KO:cell WT:WT:domain observed; do
    run features "$spec" > "$trace/features_${spec//:/_}.log" 2>&1 & children+=("$!")
  done
  for child in "${children[@]}"; do wait "$child" || status=1; done
  [[ "$status" == 0 ]] || { echo "Readout error; see $trace" >&2; exit 1; }
fi
if stage analyze; then run analysis; run external; run cell_sampling; fi
if stage report; then run audit; run figures; run report; fi
echo "Completed: $phase"
