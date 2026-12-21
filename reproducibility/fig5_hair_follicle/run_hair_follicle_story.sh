#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$repo"
python_bin=${DYNAST_PYTHON:-python}
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
if ! "$python_bin" -c 'import mpmath' >/dev/null 2>&1; then
  wheel=$(find "$repo/data/real/hair_follicle_organogenesis/derived" -path '*/wheels/mpmath-1.3.0-py3-none-any.whl' -print -quit)
  [[ -n "$wheel" ]] || { echo 'Missing mpmath in the fourdst environment.' >&2; exit 1; }
  export PYTHONPATH="$wheel:$PYTHONPATH"
fi
log_root=$("$python_bin" -c 'from dynast.utils import log_dir; from dynast.contrib.hair_follicle.design import TOPIC, RUN; print(log_dir("log_file", TOPIC, RUN))')
"$python_bin" -um dynast.contrib.hair_follicle "${1:-all}" 2>&1 | tee "$log_root/${1:-all}-$(date +%Y%m%d-%H%M%S)-$$.log"
