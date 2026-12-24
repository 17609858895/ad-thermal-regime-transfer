#!/usr/bin/env bash
# Regenerate every supplementary figure (combined + standalone subfigures) and the SI tables.
# Each figure takes about 1-3 minutes; run in the background on a shared workstation.
set -e
cd "$(dirname "$0")"
for f in figS1 figS2 figS3 figS4 figS5 figS6 figS7 figS8 figS9 figS10 figS11 figS12 figS13 figS14 figS15; do
  echo "== $f"; python "$f.py" 2>&1 | grep -v -i "warning" | tail -2
done
cd ../.. && python -E -P scripts/18_si_tables.py
