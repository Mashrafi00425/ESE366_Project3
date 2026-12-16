#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
DATA="${CIFAR_DIR:-data/cifar-10-batches-bin}"
if [[ "$DATA" != /* ]]; then DATA="$PWD/$DATA"; fi
if [[ ! -f "$DATA/test_batch.bin" || ! -f "$DATA/data_batch_5.bin" ]]; then
  if [[ -n "${CIFAR_DIR:-}" ]]; then echo "CIFAR_DIR invalid: $DATA" >&2; exit 1; fi
  bash get_cifar10.sh
fi
export OMP_NUM_THREADS=3 OMP_DYNAMIC=FALSE
{
  date -Is; uname -a; nvcc --version; nvpmodel -q 2>/dev/null || true
  command -v jetson_clocks >/dev/null && jetson_clocks --show 2>/dev/null || true
} > results/lab_environment.txt
make -j2 partition cpu_check
make cpu-check
./partition device
./partition check models/h128.bin 4 31 16 256 100 1 0 0 1
./partition check models/h128.bin 4 15 16 256 100 1 1 0 0
./partition check models/h128.bin 4 31 16 256 100 1 1 1 0
./partition profile models/h128.bin 4 31 16 256 100 1 0 0 0
if [[ "${1:-}" == "--smoke" ]]; then
  ./partition run models/h128.bin 16 31 16 256 100 1 0 0 1 "$DATA/test_batch.bin" 64 0 1
  echo 'Smoke test passed; run bash run_lab.sh --full-eval for the complete experiment.'
  exit 0
fi
python3 -u optimize.py --data "$DATA" --out results/jetson "$@" 2>&1 | tee results/lab_run.log
