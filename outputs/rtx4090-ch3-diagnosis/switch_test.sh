#!/bin/bash
# Keep the original W8 calibration and W7 replay loops. Action 2 is data4 with H1 here.
set -euo pipefail
base=$(realpath "$1")
out=$(realpath -m "$2")
mkdir -p "$out"
cd "$(dirname "$0")"
exec > "$out/switch.log" 2>&1
unset PYTHONPATH
for f in render.cu cache.cu switch.cu geometry.hpp transfer.cuh policy.py separate.py; do cmp "../../deploy/rtx4090/$f" "$base/$f"; done
python3 - "$out/diag.cu" <<'PY'
from pathlib import Path
import sys
ref = Path('../../deploy/rtx4090/switch.cu').read_text()
# Reuse the subdivision helper and the included Cache / Runner classes.
source = Path('scale.cu').read_text().split('int main(')[0]
adapter = '#define BISECT\n' + source + r'''
struct Action {
    unique_ptr<Cache> sparse;
    unique_ptr<Runner> dense;
    Action(const Scene& scene,int h,int w,int count,int bands,bool host){
        if(bands==2)sparse=make_unique<Cache>(scene,layout(scene,h,4,1,"-"),w,h,"H1",host);
        else dense=make_unique<Runner>(scene,layout(scene,h,count,bands,"-"),w*h,host);
    }
    void run(Camera c){if(sparse)sparse->run(c,false);else dense->run(c);}
    void get(Output& out){if(sparse)sparse->get(out);else dense->get(out);}
};
'''
ref = ref.replace('#include "render.cu"',adapter)
ref = ref.replace('unique_ptr<Runner> plan[4];','refine(scene); unique_ptr<Action> plan[4];')
ref = ref.replace('make_unique<Runner>(scene,layout(scene,h,counts[i],bands[i],"-"),w*h,host)', 'make_unique<Action>(scene,h,w,counts[i],bands[i],host)')
assert 'refine(scene)' in ref and 'make_unique<Action>' in ref
Path(sys.argv[1]).write_text(ref)
PY
nvcc -arch=sm_89 --fmad=false -std=c++17 -O3 -DTILE=32 -I"$PWD" "$out/diag.cu" -o "$out/diag"
args=("$base/data" R2 "$base/trace.csv" 1920 1080 600 5 "$out" auto)
"$out/diag" "${args[@]}" fit
python3 "$base/policy.py" fit "$out"
python3 "$base/separate.py" "$out" --seconds 60
"$out/diag" "${args[@]}" check
"$out/diag" "${args[@]}" time
python3 "$base/policy.py" score "$out"
