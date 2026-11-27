#!/bin/bash
set -eu
p=$(realpath "$(dirname "$0")")
bash "$p/physical.sh" > "$p/physical.log" 2>&1
bash "$p/history.sh" > "$p/history.log" 2>&1
bash "$p/readonly.sh" > "$p/readonly.log" 2>&1
