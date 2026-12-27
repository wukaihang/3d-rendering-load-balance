#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
training=$(realpath "${3:?frozen training.csv required}")
source scripts/major_common.sh
printf 'bash %q %q %q %q\n' "$0" "$models" "$out" "$training" > "$out/command.txt"
cp "$training" "$out/training.csv"
cut -d, -f1-4 "$out/training.csv" | tail -n +2 | tr ',' ' ' > "$out/prices.txt"
python3 src/reset/major_cases.py "$w" policy
(cd "$out" && sha256sum training.csv prices.txt > training.sha256 && date -u +%FT%TZ > prices.utc)
compile policy src/reset/major_policy.cu
for tag in regis dgm; do
    model=cells.bin
    if [[ $tag == dgm ]]; then model=dgm/cells.bin; fi
    cp "$w/policy.csv" "$out/$tag.trace.csv"
    cp "$w/policy.txt" "$out/$tag.cases.txt"
    echo "$tag $model 4 7 V final list sorted lag known replay" >> "$out/plan.txt"
    "$w/policy" "$models/$model" "$out/$tag.trace.csv" "$out/$tag.cases.txt" "$out/prices.txt" \
      "$out/$tag.wall" "$w/$tag.audit" 2>"$out/$tag.log" | gzip -n >"$out/$tag.csv.gz"
    gzip -nc "$w/$tag.audit" >"$out/$tag.audit.gz"
done
finish
