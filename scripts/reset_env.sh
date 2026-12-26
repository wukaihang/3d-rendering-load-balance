#!/usr/bin/env bash
set -euo pipefail
out=$1
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv > "$out/devices.csv"
python3 - "$out" <<'PY'
import csv
import platform
import subprocess
import sys
from pathlib import Path
import h5py
import numpy
import pandas
with (Path(sys.argv[1])/"environment.csv").open("w") as f:
    rows=csv.writer(f,lineterminator="\n")
    rows.writerow(["component","version"])
    for name,value in [("python",platform.python_version()),("numpy",numpy.__version__),
                       ("pandas",pandas.__version__),("h5py",h5py.__version__),
                       ("CUDA",subprocess.check_output(["nvcc","--version"],text=True).splitlines()[-2]),
                       ("CPU",subprocess.check_output(["uname","-m"],text=True).strip())]:
        rows.writerow([name,value])
PY
