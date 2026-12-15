#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${OUT_ROOT:-results/omniglot/suite}
PYTHON=${PYTHON:-python}
read -r -a SEED_ARRAY <<< "${SEEDS:-0 1 2 3 4}"
run() {
 local name=$1 n=$2 budget=$3 units=$4 steps=$5; shift 5
 local -a models=("$@")
 local -a checkpoints=(100 250 500 750 1000)
 for c in 2000 5000 10000; do if (( c <= n )); then checkpoints+=("$c"); fi; done
 local out="$ROOT/$name"
 mkdir -p "$out"
 for seed in "${SEED_ARRAY[@]}"; do
  local -a pending=()
  for model in "${models[@]}"; do
   if ! "$PYTHON" - "$out/${model}_${seed}.csv" "$n" <<'PY'
import csv,sys
try:
 with open(sys.argv[1]) as f: rows=list(csv.DictReader(f))
 final=[r for r in rows if int(r['seen'])==int(sys.argv[2])]
 assert len(final)==30 and len({(r['noise'],r['mask']) for r in final})==30
except (OSError,ValueError,KeyError,AssertionError): sys.exit(1)
PY
   then pending+=("$model"); fi
  done
  if ((${#pending[@]}==0)); then continue; fi
  nice -n 15 "$PYTHON" -u "$HERE/omniglot_mechanisms_extended.py" \
   --models "${pending[@]}" --seeds "$seed" --memories "$n" --budget "$budget" \
   --units "$units" --steps "$steps" --dim 256 --sigma 0.30 --novelty 1.6666667 \
   --gamma 1.2 --checkpoints "${checkpoints[@]}" --noises 0 0.5 1 1.5 2 3 \
   --masks 0 0.5 0.75 0.9 0.95 --threads "${THREADS:-4}" --out "$out" 2>&1 | tee -a "$out/run.log"
 done
}
base() { run reference 1000 262144 16 8 identity rbf local_rbf energy energy_m energy_n energy_mn energy_mn_nohebb; }
case "${1:-all}" in
 reference|hebbian) base;;
 steps) for s in 1 4 8 16 32; do run steps_$s 1000 262144 16 "$s" energy_mn energy_mn_nohebb; done;;
 budget) for b in 65536 131072 262144 524288; do run budget_$b 1000 "$b" 16 8 rbf local_rbf energy_mn energy_mn_nohebb; done;;
 capacity) for n in 1000 2000 5000 10000; do run capacity_$n "$n" 262144 16 8 identity rbf local_rbf energy_mn energy_mn_nohebb; done;;
 units) for u in 1 4 16 64; do run units_$u 1000 262144 "$u" 8 local_rbf energy_mn energy_mn_nohebb; done;;
 all) for exp in reference steps budget capacity units; do bash "$0" "$exp"; done;;
 *) echo 'Usage: bash run_omniglot_suite.sh [all|reference|hebbian|steps|budget|capacity|units]'; exit 2;;
esac
