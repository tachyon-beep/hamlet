set -eu
packet=$(realpath "$(dirname "$0")")
cd "$packet/source"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD/tests/test_townlet/regressions/bac" CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m pytest -o addopts= -p no:cacheprovider -q tests/test_townlet/regressions/bac/{test_replay_cuda_activation,test_rng_cuda_admission,test_sequence_history,test_sequence_inspection_native,test_recurrent_replay_rng_custody,test_recurrent_install_device,test_recurrent_prepare_device}.py -m 'not gpu' --junitxml="$packet/cpu.xml"
