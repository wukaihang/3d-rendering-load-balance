#!/usr/bin/env bash
# Supplemental configurations, preserving the original 120-case stress run.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/major_common.sh
compile stress src/reset/major_boundary.cu -DNEAR_CONTROL
"$w/stress" > "$out/stress.csv" 2> "$out/stress.log"
python3 - "$out" <<'PY'
import pandas as pd
import sys
from pathlib import Path
o=Path(sys.argv[1])
d=pd.read_csv(o/"stress.csv")
assert len(d)==420 and d["case"].nunique()==60
assert (d.groupby("case").step.agg(list).map(lambda s:s==list(range(7)))).all()
assert not d.filter(regex="error|lost_valid").to_numpy().any()
assert (d.groupby("case").eligible.sum()>0).all()
assert d[d.projection==3].near_samples.sum()==0
assert (d[d.projection==5].groupby("case")[["near_samples","near_eligible","near_old"]].sum()>0).all().all()
d.groupby("projection")[d.columns[6:]].sum().to_csv(o/"by_projection.csv")
PY
finish
