#!/usr/bin/env bash
# Rebuild and execute both Part 1 notebooks in place (run from the repo root).
set -e
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
KERNEL=${KERNEL:-python3}
python tools/build_airbnb.py
python tools/build_beijing.py
cd part1
for nb in 01_tabular_airbnb_nyc.ipynb 02_timeseries_beijing_air_quality.ipynb; do
  echo "== executing $nb"; date
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 \
    --ExecutePreprocessor.kernel_name="$KERNEL" "$nb"
done
date
