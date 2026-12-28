#!/usr/bin/env bash
# Run only a named, checked snapshot. Does not modify a stored measurement.
set -euo pipefail
cd "$(dirname "$0")/.."
base=$PWD
batch=${1:?batch, for example m2}
models=$(realpath "${2:?model directory}")
result=$(realpath -m "${3:?new output directory}")
[[ ! -e $result ]] || { echo "Output already exists: $result" >&2; exit 1; }
mkdir -p "$(dirname "$result")"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python3 analysis/baselines/major_archive.py --batch "$batch" --restore "$tmp/tree"
archive="$base/results/baselines/major/$batch"
extras=()
# Restore auxiliary inputs that the original command read from another batch.
case "$batch" in
    query) extras=(regis) ;;
    query4k) extras=(regis4k) ;;
    geoquery) extras=(geomol) ;;
    m5|unseen) extras=("$archive/forecast.csv") ;;
    transfer|geo)
        python3 analysis/baselines/major_archive.py --batch m5
        extras=("$base/results/baselines/major/m5") ;;
    policy) extras=("$archive/training.csv") ;;
esac
unset LAYERS MAPS DUMP SNAPSHOT PARALLEL_LISTS CONTINUOUS DETAILS CARDS LIST_DIAG PREFIX_DIAG
if [[ $batch == revision || $batch == parallel ]]; then
    (cd "$models" && sha256sum --quiet -c "$base/results/baselines/major/m4/models.sha256")
    cd "$tmp/tree"
    if [[ $batch == revision ]]; then
        bash scripts/revision.sh "$models" "$result"
    else
        mkdir "$result"
        bash scripts/revision_parallel.sh "$models" "$result"
    fi
    exit 0
fi
launcher=$(python3 - "$archive/command.txt" <<'PY'
import shlex,sys
from pathlib import Path
print(shlex.split(Path(sys.argv[1]).read_text())[1])
PY
)
(cd "$tmp/tree" && bash "$launcher" "$models" "$result" "${extras[@]}")
(cd "$result" && sha256sum --quiet -c checksums.sha256)
if [[ $batch == arch || $batch == policy ]]; then
    python3 "analysis/baselines/major_$batch.py" "$result" --out "$result.analysis"
elif [[ $batch == reset ]]; then
    python3 analysis/baselines/major_reset.py --batch "$result" --out "$result.analysis" --regression-only
elif [[ $batch == equality ]]; then
    python3 analysis/baselines/major_equivalence.py "$result" --out "$result.analysis/equality.csv"
elif [[ $batch != m7 && $batch != near ]]; then
    python3 analysis/baselines/major_stats.py "$result" --out "$result.analysis"
    if [[ $batch == query || $batch == query4k || $batch == geoquery || $batch == georepeat || $batch == geoseq ]]; then
        python3 analysis/baselines/major_query.py "$result" --out "$result.analysis"
    elif [[ $batch == bounds ]]; then
        python3 analysis/baselines/major_bounds.py "$result" --out "$result.analysis"
    elif [[ $batch == m8 ]]; then
        python3 analysis/baselines/major_layout.py "$result.analysis"
    elif [[ $batch == geo ]]; then
        python3 analysis/baselines/major_geometrics.py "$result" --out "$result.analysis"
    elif [[ $batch == height || $batch == unseen || $batch == normals ]]; then
        python3 analysis/baselines/major_height.py "$result" --out "$result.analysis"
    fi
fi
