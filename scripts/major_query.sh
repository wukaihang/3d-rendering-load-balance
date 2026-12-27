#!/usr/bin/env bash
# Factorial control: sorting / minimum height at fixed candidates and protocol.
set -euo pipefail
cd "$(dirname "$0")/.."
region=${3:?region regis, regis4k or geomol}
case "$region" in
    regis) resolutions=(hd) ;;
    regis4k) resolutions=(uhd) ;;
    geomol) major_input_kind=geomol; resolutions=(hd) ;;
    *) echo "Use regis, regis4k or geomol" >&2; exit 2 ;;
esac
source scripts/major_common.sh
printf 'bash %q %q %q %q\n' "$0" "$models" "$out" "$region" > "$out/command.txt"
python3 src/reset/major_cases.py "$w" screen
export PARALLEL_LISTS=1
for res in "${resolutions[@]}"; do
    if [[ $res == hd ]]; then width=1920; height=1080; else width=3840; height=2160; fi
    compile bench src/reset/coord.cu -DSCREEN_W=$width -DSCREEN_H=$height
    LIST_DIAG="$out/$res" measure "$res" cells.bin "$w/screen.csv" "$w/screen.txt" 6 V final list listH sorted sortedH
done
finish
