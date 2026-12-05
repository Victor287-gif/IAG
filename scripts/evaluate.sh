#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
benchmark=${1:-libero}; suite=${2:-libero_10}
if [ "$#" -gt 0 ]; then shift; fi
if [ "$#" -gt 0 ]; then shift; fi
case "$benchmark" in libero) trials=50 ;; liberoplus) trials=1 ;; *) exit 2 ;; esac
root="$PWD/external/$benchmark/libero/libero"
test -d "$root/assets" || { echo "Missing upstream assets: $root/assets"; exit 1; }
export LIBERO_CONFIG_PATH="$PWD/.benchmark-config/$benchmark"
mkdir -p "$LIBERO_CONFIG_PATH"
printf 'benchmark_root: %s\nassets: %s/assets\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\n' "$root" "$root" "$root" "$root" "$root" > "$LIBERO_CONFIG_PATH/config.yaml"
run_name=${IAG_RUN_NAME:-$(date +%Y%m%d-%H%M%S)-$$}
out="results/$benchmark/$suite/$run_name"
export OPENPI_VIDEO_OUT_PATH="$out/videos"
export OPENPI_TRAJECTORY_OUT_PATH="$out/traj"
export OPENPI_LOG_FILE_PATH="$out/eval.log"
export MUJOCO_GL=${MUJOCO_GL:-egl}
mkdir -p "$out"
export PYTHONPATH="$PWD/external/$benchmark:$PWD/packages/openpi-client/src"
exec ".venv-$benchmark/bin/python" examples/libero/main.py --host 127.0.0.1 --task-suite-name "$suite" --num-trials-per-task "$trials" "$@"
