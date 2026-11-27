#!/bin/bash
set -eu
packet=$(realpath "$(dirname "$0")")
role=$1
shift
src="$packet/source"
if [[ "$role" == red* ]]; then src="$packet/../../nyx-sample-signature-3RAjslP0/source"; fi
cd "$src"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$src/src:$src:$src/tests/test_townlet/regressions/bac" CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$packet/source/.venv/bin/python" -m pytest -c pyproject.toml --rootdir "$src" -o addopts= -p no:cacheprovider -q "$@" --junitxml="$packet/$role.xml"
