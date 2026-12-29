#!/bin/bash
# Reruns every experiment whose network outputs are stored in outputs/, checks the formulas, and prints all tables.
# No GPU needed. PYTHON selects the interpreter and JOBS the number of parallel processes.
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1
PY=${PYTHON:-python3}
JOBS=${JOBS:-10}

# prints "NETWORK SEED" for every stored file of a network
stored() { ls outputs/$1_*.npz 2>/dev/null | sed 's/.*\/\(.*\)_\(.*\)\.npz/\1 \2/'; }

# 1. main evaluation, the other experiments compare their fits with it
stored '*' | sed 's/^/scripts\/evaluate.py outputs /' | xargs -r -P "$JOBS" -L 1 "$PY" || exit 1

# 2. all other experiments
{
  stored '*' | while read -r run; do
    echo "scripts/controls.py outputs $run"
    echo "scripts/details.py outputs $run"
  done
  stored reedl | while read -r run; do
    echo "scripts/few_images.py outputs $run"
    [ -f "outputs_fresh/${run/ /_}.npz" ] && echo "scripts/fresh_images.py outputs outputs_fresh $run"
  done
  for net in edl iedl redl reedl; do
    if [ "$(stored $net | wc -l)" = 5 ]; then
      echo "scripts/analysis.py outputs $net"
      echo "scripts/ensemble.py outputs $net"
    fi
  done
} | xargs -r -P "$JOBS" -L 1 "$PY" || exit 1

# 3. formulas and tables
"$PY" scripts/check_theory.py && "$PY" scripts/make_tables.py
