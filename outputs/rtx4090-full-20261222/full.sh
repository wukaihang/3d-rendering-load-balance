#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/geo-rtx4090"
unset PYTHONPATH DATA ZOOM WIDTH HEIGHT PART TRACE_FILE TRANSPORT BACKEND VARIANTS
export ARCH=sm_89 PYTHONUNBUFFERED=1
mkdir -p logs
exec >>logs/run.log 2>&1
trap 'rc=$?; echo "$(date -u +%FT%TZ) EXIT $rc"' EXIT
echo "$$" > logs/pid
echo "$(date -u +%FT%TZ) PREFLIGHT"
sha256sum -c SHA256SUMS
python3 verify_v3.py
python3 prepare.py R1
python3 prepare.py R2
sha256sum data/R{1,2}/*.{zip,ts} > logs/data.sha256
bash run.sh probe
for b in V01 V03 V05 V06 V02 V07 V08 V09; do
  echo "$(date -u +%FT%TZ) START $b"
  env -u PYTHONPATH python3 batch.py --batch "$b" --dataset both --execute | tee "logs/$b.log"
  dir=$(awk '/^OUTPUT /{print $2;exit}' "logs/$b.log")
  test -s "$dir/completed.csv" && test -s "$dir/replays.csv" && test -s "$dir/paired.csv" || exit 2
  if [[ $b == V03 ]]; then
    for ds in R1 R2; do python3 separate.py "$dir/$ds" --seconds 60 > "logs/solver-$ds.log"; done
  fi
  echo "$(date -u +%FT%TZ) ACCEPT $b $dir"
done
