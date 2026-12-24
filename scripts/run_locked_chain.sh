#!/bin/bash
# Background chain for protocol v1: main run, MAG sensitivity, thermo_bin classification benchmark.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NJOBS=4
PY=/d/Anaconda/python.exe
$PY 11_locked_nested_loso.py AGG    > ../results/logs/locked_v1_AGG.log 2>&1
$PY 11_locked_nested_loso.py THERMO > ../results/logs/locked_v1_THERMO.log 2>&1
$PY 04_stack_conformal_clf.py thermo_bin AGG > ../results/logs/clf_thermo_bin_AGG.log 2>&1
echo CHAIN_DONE >> ../results/logs/locked_v1_AGG.log
