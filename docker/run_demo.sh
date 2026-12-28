#!/usr/bin/env bash
# Short demo: 2 cases with SDF-Pack (checking the fast SDF against the authors'), DBL and random placement.
set -euo pipefail
OUT=$(mktemp -d)
timeout 1800 python docker/run_cases.py --setting fixed --method sdf --start 0 --end 2 --out "$OUT" --check | tee "$OUT/log"
timeout 600 python docker/run_cases.py --setting fixed --method dblf --start 0 --end 2 --out "$OUT"
timeout 600 python docker/run_cases.py --setting fixed --method random --start 0 --end 2 --out "$OUT"
python docker/analyse.py "$OUT"
cells=FAIL; rows=FAIL
finished=$(cat "$OUT"/*.csv | grep -c ',ok' || true)
if grep -q ' 0 differing cells' "$OUT/log"; then cells=PASS; fi
if [ "$finished" = 6 ]; then rows=PASS; fi
echo "[demo] fast SDF equal to construct_sdf(): $cells"
echo "[demo] finished runs: $finished of 6: $rows"
if [ "$cells$rows" = PASSPASS ]; then
  echo "[demo] RESULT: PASS"
else
  echo "[demo] RESULT: FAIL"; exit 1
fi
