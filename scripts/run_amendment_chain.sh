#!/bin/bash
# Amendment v1.1 stress tests; starts after the main chain finishes (waits for CHAIN_DONE).
cd "$(dirname "$0")"
# (runs immediately, alongside the MAG sensitivity run)
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NJOBS=4
PY=/d/Anaconda/python.exe
OUTER=country INNER=study     $PY 11_locked_nested_loso.py AGG > ../results/logs/locked_v1_country_study.log 2>&1
OUTER=country INNER=country   $PY 11_locked_nested_loso.py AGG > ../results/logs/locked_v1_country_country.log 2>&1
OUTER=continent INNER=country $PY 11_locked_nested_loso.py AGG > ../results/logs/locked_v1_continent_country.log 2>&1
echo AMEND_DONE >> ../results/logs/locked_v1_continent_country.log
