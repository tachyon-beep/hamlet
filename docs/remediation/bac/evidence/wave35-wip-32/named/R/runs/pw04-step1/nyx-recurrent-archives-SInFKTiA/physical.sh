set -eu
packet=$(realpath "$(dirname "$0")")
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for role in red green; do
    src="$packet/source"
    if [[ "$role" == red ]]; then src="$packet/../nyx-h1-h2-EDpJWzc8/recurrent-prepare-04/source"; fi
    cd "$src"
    export PYTHONPATH="$PWD/src:$PWD/tests/test_townlet/regressions/bac"
    mkdir "$packet/$role"
    for family in uniform priority inspection; do
        cases=(read)
        if [[ "$role" == green ]]; then cases=(read poison cpu fault); fi
        for mode in "${cases[@]}"; do .venv/bin/python "$packet/physical.py" "$role" "$family" "$mode"; done
    done
done
