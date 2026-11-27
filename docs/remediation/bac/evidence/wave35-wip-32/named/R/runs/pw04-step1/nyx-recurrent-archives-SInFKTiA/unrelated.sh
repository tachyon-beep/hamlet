set -eu
packet=$(realpath "$(dirname "$0")")
cd "$packet/source"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD/tests/test_townlet/regressions/bac"
for family in uniform priority; do .venv/bin/python "$packet/unrelated.py" "$family"; done
