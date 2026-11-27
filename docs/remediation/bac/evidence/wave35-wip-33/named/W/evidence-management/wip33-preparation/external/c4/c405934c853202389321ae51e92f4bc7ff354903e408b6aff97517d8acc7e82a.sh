set -eu
d=/tmp/pw04-runner-final-CHEh6Yrm/attempt02
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src:$PWD"
for family in recurrent-1 feedforward-1 dueling-1 token_set-1 recurrent-0 dueling-0 token_set-0; do
    for kind in clock tail moment; do
        .venv/bin/python "$d/fault.py" "$family" "$kind" > "$d/$family-fault-$kind.log" 2>&1
    done
done
