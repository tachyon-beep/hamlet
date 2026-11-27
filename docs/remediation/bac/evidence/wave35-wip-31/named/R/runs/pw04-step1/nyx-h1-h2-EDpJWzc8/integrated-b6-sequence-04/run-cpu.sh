set -eu
packet=$(cd "$(dirname "$0")" && pwd)
cd "$packet/source"
export PYTHONPATH="$PWD/src:$PWD" CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
.venv/bin/python -m pytest -c "$PWD/pyproject.toml" --rootdir "$PWD" -o addopts= -p no:cacheprovider -q tests/test_townlet/regressions/bac/{test_replay_cuda_activation,test_rng_cuda_admission,test_recurrent_replay_rng_custody,test_replay_rng_custody,test_sequence_history,test_sequence_inspection_native,test_recurrent_per,test_recurrent_per_native,test_replay_cuda_producer,test_native_sequential_replay_data,test_post_poison_serialization}.py -m 'not gpu' --junitxml="$packet/cpu-01.xml"
