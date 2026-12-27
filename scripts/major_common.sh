#!/usr/bin/env bash
# Source from the repository root with positional arguments MODELS, NEW_OUTPUT.
set -euo pipefail
export LC_ALL=C
models=$(realpath "${1:?models directory with cells.bin and dgm/cells.bin}")
out=$(realpath -m "${2:?new output directory}")
[[ ! -e "$out" ]] || { echo "Refusing to overwrite $out" >&2; exit 1; }
mkdir -p "$out"
w=$(mktemp -d)
trap 'rm -rf -- "$w"' EXIT
unset LAYERS MAPS DUMP SNAPSHOT PARALLEL_LISTS CONTINUOUS DETAILS CARDS LIST_DIAG PREFIX_DIAG
printf 'bash %q %q %q\n' "$0" "$models" "$out" > "$out/command.txt"
exec 3>"$out/commands.log"
BASH_XTRACEFD=3
set -x
date -u +%FT%TZ > "$out/start.utc"
bash scripts/reset_env.sh "$out"
nvidia-smi topo -m > "$out/topology.txt"
nvidia-smi --query-gpu=index,name,memory.used,temperature.gpu,clocks.sm,power.limit --format=csv > "$out/start.csv"
lscpu > "$out/cpu.txt"
nvcc --version > "$out/compiler.txt"
g++ --version >> "$out/compiler.txt"
# No Git dependency. Include launch scripts, local headers, inputs and preprocessing.
files=(src/reset/*.{cu,cuh,py} src/renderer/*.{cuh,hpp} scripts/{major*.sh,reset_env.sh}
       results/coord/{trace.csv,*.txt} results/revision/{trace.csv,space.txt,parallel/{cases.txt,trace.csv},sources.sha256})
if [[ ${major_input_kind:-dutch} == geomol ]]; then
    files+=(data/GeoMol17/{sources.csv,geometry.sha256,layers.csv})
fi
if [[ ${major_test_kind:-} == reset ]]; then
    files+=(results/major/equality/{sources.sha256,sources.tar.gz})
fi
if [[ ${major_test_kind:-} == height ]]; then
    files+=(docs/第三章小论文/高度界验证方案.md)
fi
sha256sum "${files[@]}" > "$out/sources.sha256"
tar -czf "$out/sources.tar.gz" "${files[@]}"
if [[ ${major_input_kind:-dutch} == synthetic ]]; then
    # Inputs are completely specified in the hashed translation unit.
    : > "$out/models.sha256"
elif [[ ${major_input_kind:-dutch} == geomol ]]; then
    (cd "$models" && sha256sum cells.bin layers.csv) > "$out/models.sha256"
    diff data/GeoMol17/geometry.sha256 "$out/models.sha256"
else
    (cd "$models" && sha256sum cells.bin dgm/cells.bin) > "$out/models.sha256"
    diff <(tail -2 results/revision/sources.sha256 | cut -d' ' -f1) <(cut -d' ' -f1 "$out/models.sha256")
fi
# Compile and read traces only from the frozen files, even if the workspace is edited.
tar -xzf "$out/sources.tar.gz" -C "$w"
cd "$w"
sha256sum --quiet -c "$out/sources.sha256"
flags=(-O3 -std=c++17 -arch=sm_89 --fmad=false -Isrc/renderer)
compile() {
    local target=$1 source=$2
    shift 2
    nvcc "${flags[@]}" "$@" "$source" -o "$w/$target" 2>> "$out/compile.log"
    (cd "$w" && sha256sum "$target") >> "$out/binaries.sha256"
}
measure() {
    local tag=$1 model=$2 trace=$3 cases=$4 repeats=$5
    shift 5
    cp "$trace" "$out/$tag.trace.csv"
    cp "$cases" "$out/$tag.cases.txt"
    printf '%s %s %s %s %s\n' "$tag" "$model" "${CARDS:-4}" "$repeats" "$*" >> "$out/plan.txt"
    DETAILS="$w/$tag.audit" CONTINUOUS="$out/$tag.wall" \
      "$w/bench" "$models/$model" "$out/$tag.trace.csv" "$out/$tag.cases.txt" "$repeats" 1 "$@" \
      2>"$out/$tag.log" | gzip -n > "$out/$tag.csv.gz"
    gzip -nc "$w/$tag.audit" > "$out/$tag.audit.gz"
}
finish() {
    # Never label output as complete after compilation/runtime failure.
    date -u +%FT%TZ > "$out/end.utc"
    nvidia-smi --query-gpu=index,temperature.gpu,clocks.sm,power.draw --format=csv > "$out/end.csv"
    set +x
    unset BASH_XTRACEFD
    (cd "$out" && find . -maxdepth 1 -type f ! -name checksums.sha256 -print0 | sort -z | xargs -0 sha256sum > checksums.sha256)
    printf 'Completed %s\n' "$out"
}
