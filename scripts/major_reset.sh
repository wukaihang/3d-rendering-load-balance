#!/usr/bin/env bash
# Compare the frozen pre-fix source and the synchronized audit. No performance data.
set -euo pipefail
cd "$(dirname "$0")/.."
major_test_kind=reset
source scripts/major_common.sh
mkdir "$w/original"
tar -xzf results/major/equality/sources.tar.gz -C "$w/original"
(cd "$w/original" && sha256sum --quiet -c "$w/results/major/equality/sources.sha256")
# Both use identical headers and the same regression harness.
for path in src/reset/*.cuh src/reset/whole.cu src/renderer/*.{hpp,cuh}; do
    cmp "$w/original/$path" "$path"
done
compile before src/reset/major_reset.cu -I"$w/original/src/reset"
compile after src/reset/major_reset.cu -I"$w/src/reset"
for version in before after; do
    for setup in one row layer; do
        cards=4; layer=0
        if [[ "$setup" == one ]]; then cards=1; fi
        if [[ "$setup" == layer ]]; then layer=1; fi
        tag="$version.$setup"
        DETAILS="$w/$tag.audit" "$w/$version" "$models/cells.bin" results/revision/trace.csv "$cards" "$layer" \
            > "$out/$tag.pixels.csv" 2> "$out/$tag.log"
        gzip -nc "$w/$tag.audit" > "$out/$tag.audit.gz"
    done
done
finish
