#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/major_common.sh
compile stress src/reset/major_boundary.cu
"$w/stress" > "$out/stress.csv" 2> "$out/stress.log"
python3 - "$out" <<'PY'
import pandas as pd
import sys
from pathlib import Path
o=Path(sys.argv[1])
d=pd.read_csv(o/"stress.csv")
assert len(d)==840 and d["case"].nunique()==120
assert (d.groupby("case").step.agg(list).map(lambda s:s==list(range(7)))).all()
assert not d.filter(regex="error|lost_valid").to_numpy().any()
assert (d[["samples","required","old","invalid","tile_edge","viewport_edge","near_threshold","admitted"]].sum()>0).all()
d.groupby("projection")[d.columns[6:]].sum().to_csv(o/"by_projection.csv")
PY
finish
