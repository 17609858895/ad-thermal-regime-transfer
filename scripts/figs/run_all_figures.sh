#!/usr/bin/env bash
# Regenerate every main figure (combined + standalone subfigures) with the shared kit.
set -e
cd "$(dirname "$0")"
for f in fig1 fig2 fig3 fig4 fig5 fig6 fig7; do
  echo "== $f"; python "$f.py" 2>&1 | grep -v -i "warning" | tail -2
done
