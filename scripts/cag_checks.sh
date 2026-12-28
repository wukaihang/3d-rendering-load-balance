#!/usr/bin/env bash
# Run the C01–C05 authors' diagnostics separately from all timings.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 PARALLEL_LISTS=1
unset DETAILS LIST_DIAG PREFIX_DIAG LAYERS MAPS DUMP SNAPSHOT CONTINUOUS CARDS
models=$(realpath "${1:?path to Dutch models}")
out=$(realpath -m "${2:?new results directory}")
mkdir "$out"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
date -u +%FT%TZ > "$out/start.utc"
files=(scripts/{cag_checks,reset_env}.sh src/renderer/*.{hpp,cuh} src/reset/*.{cu,cuh}
       results/major/m4/{models.sha256,control_{fresh,cross}.{trace.csv,cases.txt}}
       results/major/m8/row.{trace.csv,cases.txt} results/revision/trace.csv)
sha256sum "${files[@]}" > "$out/sources.sha256"
tar -czf "$out/sources.tar.gz" "${files[@]}"
tar -xzf "$out/sources.tar.gz" -C "$work"
cd "$work"
sha256sum --quiet -c "$out/sources.sha256"
(cd "$models" && sha256sum -c "$work/results/major/m4/models.sha256") > "$out/models.log"
bash scripts/reset_env.sh "$out"
lscpu > "$out/cpu.txt"
nvidia-smi topo -m > "$out/topology.txt"
nvcc --version > "$out/nvcc.txt"
g++ --version >> "$out/nvcc.txt"
flags=(-O3 -std=c++17 -arch=sm_89 --fmad=false -Isrc/renderer -Isrc/reset)
printf '%s\n' "${flags[*]}" > "$out/flags.txt"
jobs=()
for test in major_equivalence major_reset cag_feedback cag_endpoints cag_visibility; do
    nvcc "${flags[@]}" "src/reset/$test.cu" -o "$test" > "$out/$test.compile.log" 2>&1 &
    jobs+=("$!")
done
for job in "${jobs[@]}"; do wait "$job"; done
sha256sum major_equivalence major_reset cag_{feedback,endpoints,visibility} > "$out/binaries.sha256"
echo "CPU intervals, invalid inputs, GPU equivalence and fallback"
./major_equivalence "$out" > "$out/equivalence.log" 2>&1
for tag in fresh cross; do
    model=cells.bin
    if [[ $tag == cross ]]; then model=dgm/cells.bin; fi
    echo "Controller $tag"
    ./cag_feedback "$models/$model" results/major/m4/control_"$tag".{trace.csv,cases.txt} \
        "$out/$tag.feedback.csv" > "$out/$tag.feedback.log" 2>&1
done
echo "Minimum and adjacent thresholds"
./cag_endpoints "$models/cells.bin" "$out/endpoint" > "$out/endpoint.log" 2>&1
for setup in one row layer; do
    echo "Audit reset $setup"
    cards=4; layer=0
    if [[ $setup == one ]]; then cards=1; fi
    if [[ $setup == layer ]]; then layer=1; fi
    DETAILS="$out/$setup.audit.csv" ./major_reset "$models/cells.bin" results/revision/trace.csv "$cards" "$layer" \
        > "$out/$setup.pixels.csv" 2> "$out/$setup.reset.log"
done
for test in regis dgm row layer; do
    echo "Occlusion $test"
    layout=row
    case "$test" in
      regis) model=cells.bin; ref=results/major/m4/control_fresh ;;
      dgm) model=dgm/cells.bin; ref=results/major/m4/control_cross ;;
      row|layer) model=cells.bin; ref=results/major/m8/row; layout=$test ;;
    esac
    ./cag_visibility "$models/$model" "$ref.trace.csv" "$ref.cases.txt" "$layout" \
        "$out/$test.visibility.csv" > "$out/$test.visibility.log" 2>&1
done
date -u +%FT%TZ > "$out/end.utc"
(cd "$out" && find . -maxdepth 1 -type f ! -name checksums.sha256 -print0 | sort -z | xargs -0 sha256sum > checksums.sha256)
