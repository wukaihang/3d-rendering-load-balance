#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/major_common.sh
arms=(dense sparse K11 joint final)
compile edges src/reset/revision_edges.cu
for method in "${arms[@]}"; do
    echo "$method" >> "$out/edges.txt"
    "$w/edges" "$method" >> "$out/edges.txt" 2>&1
done
compile bench src/reset/coord.cu
for dataset in fresh cross; do
    file=cells.bin
    if [[ $dataset == cross ]]; then file=dgm/cells.bin; fi
    measure "$dataset" "$file" results/coord/trace.csv "results/coord/$dataset.txt" 15 "${arms[@]}"
done
# Same inputs as historical Table 1, fresh executable and paired repeats.
for dataset in fresh cross; do
    file=cells.bin
    if [[ $dataset == cross ]]; then file=dgm/cells.bin; fi
    measure "control_$dataset" "$file" results/coord/trace.csv "results/coord/$dataset.txt" 6 V DU costV3 incV fullID final
done
finish
