#!/usr/bin/env bash
# Nine fixed cameras. Ten orders rotate all methods through every slot once.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/major_common.sh
arms=(single oneView V fullID final slView sfV sfFull sfUniform sfHist)
compile arch src/reset/major_arch.cu
cp results/revision/trace.csv "$out/space.trace.csv"
cp results/revision/space.txt "$out/space.cases.txt"
printf 'space cells.bin 4 10 %s\n' "${arms[*]}" > "$out/plan.txt"
"$w/arch" "$models/cells.bin" "$out/space.trace.csv" "$out/space.cases.txt" 10 \
    "$out/space.wall" "$w/space.audit" "${arms[@]}" 2>"$out/space.log" | gzip -n > "$out/space.csv.gz"
gzip -nc "$w/space.audit" > "$out/space.audit.gz"
echo method,gpu,requested,allocated > "$out/memory.csv"
for method in "${arms[@]}"; do
    "$w/arch" "$models/cells.bin" --memory "$method" >> "$out/memory.csv" 2>> "$out/memory.log"
done
finish
