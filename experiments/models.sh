#!/usr/bin/env bash
# Export the two Dutch grids, either from local NetCDF inputs or from the frozen source URLs.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(realpath -m "${1:?new output directory}")
[[ ! -e $out ]] || { echo "Output already exists: $out" >&2; exit 1; }
mkdir -p "$out/dgm"
if [[ $# == 3 ]]; then
    regis=$(realpath "$2")
    dgm=$(realpath "$3")
elif [[ $# == 1 ]]; then
    regis="$out/REGIS.nc"
    dgm="$out/DGM.nc"
    curl -fsSL --retry 3 https://www.dinodata.nl/opendap/REGIS/REGIS.nc -o "$regis"
    curl -fsSL --retry 3 https://www.dinodata.nl/opendap/DGM/DGM.nc -o "$dgm"
else
    echo "Expected OUT or OUT REGIS.nc DGM.nc" >&2
    exit 2
fi
PYTHONPATH=src/datasets python3 - "$out" "$regis" "$dgm" <<'PY'
from pathlib import Path
import hashlib,sys
from regis import export
out,regis,dgm=map(Path,sys.argv[1:])
expected=[s.split()[0] for s in Path("results/baselines/revision/data.sha256").read_text().splitlines()]
for path,checksum in zip([regis,dgm],expected,strict=True):
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=checksum:
            raise ValueError(f"Different input version {path}")
export(out,regis,132)
export(out/"dgm",dgm,35)
PY
expected=$PWD/results/baselines/major/m4/models.sha256
(cd "$out" && sha256sum -c "$expected")
