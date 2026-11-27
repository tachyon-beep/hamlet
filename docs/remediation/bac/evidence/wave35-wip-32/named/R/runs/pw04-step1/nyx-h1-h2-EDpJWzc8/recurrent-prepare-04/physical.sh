#!/bin/bash
set -eu
p=$(realpath "$(dirname "$0")")
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=GPU-6198007d-505f-920d-088c-957818fc0988,GPU-d5b931ca-445e-0e51-004f-ead3b68d6ece
for role in red green; do
  src="$p/source"
  if [ "$role" = red ]; then src="$p/../../nyx-sample-signature-3RAjslP0/source"; fi
  export PYTHONPATH="$src/src:$src/tests/test_townlet/regressions/bac"
  for probe in wire:cold:uniform wire:cold:priority wire:empty:uniform wire:mixed:priority wire:wrong:uniform wire:prefix:uniform dto:empty:priority dto:mixed:uniform mode:mixed:priority archive:empty:priority; do
    IFS=: read -r route mode family <<< "$probe"
    "$p/source/.venv/bin/python" -P "$p/physical.py" "$role" "$route" "$mode" "$family"
  done
done
