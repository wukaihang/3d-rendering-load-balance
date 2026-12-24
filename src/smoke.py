"""End-to-end smoke test for the Chapter 3/4 experiment code.

Checks, on a minimal scope (R1, W1/W2, both widths for 3-1; 1080p for 3-2;
archived M00 for 4-x), that the primary metrics are produced and that the key
invariants hold:

  * 3-1: non-trivial provable reuse and *zero* false reuse (an identical
    summary implies bit-identical pixels);
  * 3-2: the update layer drives the operation failure rate to zero;
  * 4-1: the capacity model reproduces the 2-card/4-card phase transition;
  * 4-3: the XOR triplet has alignment ~1 while the natural control is ~0.25.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.chapter3 import compare, determine, predict, update_layer  # noqa: E402
from src.chapter4 import baselines, capacity, workpoint  # noqa: E402
from src.common import io  # noqa: E402

TILE = 32


def check(name: str, ok: bool, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}: {name} {detail}")
    if not ok:
        raise SystemExit(1)


def verify_ch3_predict(out: Path):
    # W1 (cut), W2 (hide) and Motion (view) cover all three operation classes.
    for tr in ("W1", "W2", "Motion"):
        for w in (960, 1920):
            agg = predict.aggregate(predict.classify(out, "R1", tr, w))
            t = agg["total"]
            reuse = t["reuse"] / t["tiles"]
            check(f"3-1 {tr}@{w} reuse non-trivial", reuse > 0.5, f"reuse={reuse:.3f}")
            # zero false reuse on three sampled frames
            truth = io.load_rgba(out, "R1", tr, w)
            nx, ny, tile, gw, gmask, dmin, dmax = io.read_tiles(out, "R1", tr, w)
            for f in (5, 20, 50):
                same = (gmask[f] == gmask[f - 1]).all(-1) & (dmin[f] == dmin[f - 1]) & (dmax[f] == dmax[f - 1])
                ci = truth[f][..., :3].astype(np.int64)
                pi = truth[f - 1][..., :3].astype(np.int64)
                bad = 0
                for ty in range(ny):
                    for tx in range(nx):
                        if same[ty, tx]:
                            y0, x0 = ty * tile, tx * tile
                            if bool((ci[y0:y0+tile, x0:x0+tile] != pi[y0:y0+tile, x0:x0+tile]).any()):
                                bad += 1
                check(f"3-1 {tr}@{w} frame {f} zero false reuse", bad == 0, f"false={bad}")


def verify_ch3_update(out: Path):
    for tr in ("W1", "W2"):
        for mode in ("420", "lowres"):
            rows, base_b = update_layer.analyze(out, "R1", tr, mode, 1920)
            s = update_layer.summarize(rows, base_b, mode)
            check(f"3-2 {tr}/{mode} failure after == 0", s.get("failure_rate_after") == 0.0)
            check(f"3-2 {tr}/{mode} flipped > 0", s.get("flipped_pixels", 0) > 0,
                  f"flipped={s.get('flipped_pixels')}")
            check(f"3-2 {tr}/{mode} update bytes bounded", 0 < s["update_bytes"] < s["base_bytes"])


def verify_ch4(repo: Path):
    rows = capacity.load_rows(repo / "data/m00")
    cal = capacity.calibrate(rows)
    r2 = capacity.capacity(cal, 8, 60, 2, "wide", None)
    r4 = capacity.capacity(cal, 8, 60, 4, "wide", None)
    check("4-1 2-card wide fails", r2["pass_tenants"] == 0, f"pass={r2['pass_tenants']}")
    check("4-1 4-card wide passes", r4["pass_tenants"] == 8, f"pass={r4['pass_tenants']}")

    xor = workpoint.statistics(workpoint.trace(12, 224, xor=True), xor=True)
    nat = workpoint.statistics(workpoint.trace(12, 224, xor=False), xor=False)
    check("4-3 xor triple alignment ~1", xor["triple_alignment"][0] > 0.9,
          f"alignment={xor['triple_alignment']}")
    check("4-3 natural alignment ~0.25", 0.1 < nat["triple_alignment"][0] < 0.5,
          f"alignment={nat['triple_alignment']}")
    check("4-3 pairwise balanced", xor["pairwise_rate"][0] > 0.15,
          f"pairwise={xor['pairwise_rate']}")

    tr = workpoint.trace(12, 224, xor=True)
    comp = {r["scheme"]: r for r in baselines.compare(tr, cal, xor=True)}
    check("4-3 replay beats equal", comp["replay"]["worst_p95_ms"] < comp["equal"]["worst_p95_ms"],
          f"replay={comp['replay']['worst_p95_ms']} equal={comp['equal']['worst_p95_ms']}")


def verify_ch3_compare(out: Path):
    for tr in ("W1", "W2"):
        rows = compare.compare(out, "R1", tr, base_modes=("420",), w=1920)
        m = {r["scheme"]: r for r in rows}
        check(f"3-2 compare {tr} update rate 1.0", m["420+update"]["keeping_rate"] == 1.0)
        check(f"3-2 compare {tr} update < all_changed bytes",
              m["420+update"]["total_bytes"] <= m["420+all_changed"]["total_bytes"],
              f"update={m['420+update']['total_bytes']} all={m['420+all_changed']['total_bytes']}")
        schemes, tiles = determine.determine(out, "R1", tr, 1920)
        det = {r["scheme"]: r for r in determine.aggregate(schemes, tiles)}
        # The weak summary (3-1) is *not* safe: it reports zero false reuse only
        # by the old tautology, and can drop real changes on the clip operation.
        # The exact C1 certificate must achieve zero false reuse.
        if "C1" in det:
            check(f"3-1 compare {tr} C1 zero false reuse", det["C1"]["false_reuse"] == 0,
                  f"weak={det['3-1']['false_reuse']} C1={det['C1']['false_reuse']}")
        check(f"3-1 compare {tr} full_redraw zero reuse", det["full_redraw"]["reuse"] == 0)


def main():
    repo = Path(__file__).resolve().parents[1]
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/smoke")
    verify_ch3_predict(out)
    verify_ch3_update(out)
    verify_ch3_compare(out)
    verify_ch4(repo)
    print("ALL SMOKE CHECKS PASSED")


if __name__ == "__main__":
    main()
