#!/bin/bash
set -eu
d="$(realpath "$(dirname "$0")")"
o="$(realpath "$d/../pw05-owner-p9ZoF0qn")"
s="$(dirname "$(jq -r .candidate_manifest.path "$o/review-subject.json")")/source"
cd "$s"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$s/src:$s:$o"
name="$1"
shift
mkdir "$d/$name"
export RECEIPT="$d/$name/pytest" HYPOTHESIS_STORAGE_DIRECTORY="$d/$name/hypothesis"
"$s/.venv/bin/python" -B -m pytest -c "$s/pyproject.toml" --rootdir "$s" --no-cov -p no:cacheprovider -p pw05_probe --import-mode=importlib -q --basetemp="$d/$name/tmp" --junitxml="$d/$name/result.xml" "$@" > "$d/$name/test.log" 2>&1
