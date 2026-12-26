#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
g++ -O2 -std=c++17 -I src/renderer src/renderer/tile_case.cpp -o "$work/tile_case"
"$work/tile_case"

python3 -B - <<'PY'
import csv
from src.reset.policy import CAP, METHODS, layout, score, trace

with open('data/交互状态序列.csv', encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))
for name in ('W5', 'W6'):
    assert [int(r['frame']) for r in rows if r['dataset']=='R2' and r['trace']==name] == list(range(600))
pilot = trace('shared', 16, 41, 8)
assert pilot == trace('shared', 16, 41, 8)
assert trace('surprise', 16, 41) != trace('surprise', 16, 42)
for method in METHODS:
    cards = layout(method, pilot, 41)
    assert len(cards) == 4 and set().union(*cards) == set(range(16))
    assert all(len(c) == len(set(c)) <= CAP for c in cards)
    if method in ('rescue', 'window', 'burst', 'readers'):
        assert cards == layout('pair', pilot, 41)
for users, duration in [(1, 32), (8, 4)]:
    result = score(users, duration, 1, [(0, 6)]*2, 6, 4, 0, 0.2)
    assert (result[-1] > 0) == (users == 8)
print('Trace, placement and equal-hit checks passed')
PY
