#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/major_common.sh
compile edges src/reset/revision_edges.cu
"$w/edges" direct > "$out/edges.txt" 2>&1
compile bench src/reset/coord.cu
for dataset in fresh cross; do
    file=cells.bin
    if [[ $dataset == cross ]]; then file=dgm/cells.bin; fi
    measure "$dataset" "$file" results/coord/trace.csv "results/coord/$dataset.txt" 15 incV matched direct K11 final
done
finish
