#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR"

rm -f results/*.csv
mkdir -p results images

echo "=== 1. Проверка корректности (N = 100, 1000, 10000; p = 1, 2, 4, 8) ==="
for P in 1 2 4 8; do
    mpiexec -n "$P" python -m src.benchmark_lab7 --config configs/lab7.json --mode verify
done

echo "=== 2. Замеры производительности (N = 10 000 .. 1 000 000; p = 1, 2, 4, 8) ==="
for P in 1 2 4 8; do
    echo "--- Запуск на p=$P ---"
    mpiexec -n "$P" python -m src.benchmark_lab7 --config configs/lab7.json --mode benchmark
done

echo "=== 3. Построение графиков ==="
python scripts/plot_lab7.py

echo "=== Готово! Таблицы в results/, графики в images/ ==="
