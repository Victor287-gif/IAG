#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
benchmark=${1:-libero}
case "$benchmark" in
 libero) url=https://github.com/Lifelong-Robot-Learning/LIBERO.git; revision=f3f4222e5846379e4b8ccfc281fba949309e8554 ;;
 liberoplus) url=https://github.com/sylvestf/LIBERO-plus.git; revision=33cecef43ad171c97820ca2c667815a0f0ee240d ;;
 *) echo "Usage: bash scripts/setup_benchmark.sh libero|liberoplus"; exit 2 ;;
esac
mkdir -p external
if [ ! -d "external/$benchmark" ]; then git clone "$url" "external/$benchmark"; fi
git -C "external/$benchmark" checkout "$revision"
uv venv --python 3.10 ".venv-$benchmark"
uv pip sync --python ".venv-$benchmark/bin/python" examples/libero/eval_requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
uv pip install --python ".venv-$benchmark/bin/python" --no-deps -e "external/$benchmark"
uv pip install --python ".venv-$benchmark/bin/python" --no-deps -e packages/openpi-client
echo "Download the benchmark assets per its upstream README before evaluation."
