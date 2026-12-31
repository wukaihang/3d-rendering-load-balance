"""Check the fail-fast GPU/CPU oracle run. Never infer zero errors from a partial log."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse
import pandas as pd
from major_stats import save

BASE = Path(R("results/baselines/major"))
ARMS = """V DU incV fullID idDU sDU inc matched dense sparse K11 joint final direct copyID
        tiles list listH sorted sortedH top2 top4 top4H top4C top4HC finalC""".split()
LENGTHS = [0, 1, 2, 4, 7, 8, 9, 15, 16, 31, 32, 33, 64, 129, 513, 1025]
WINNERS = [0, 0, 2, 1, 2, 1, -1, 1, 1, 1, 1, -1, 1]


def verify(folder, out):
    assert (folder / "checksums.sha256").is_file() and (folder / "end.utc").is_file()
    a = pd.read_csv(folder / "intervals.csv")
    assert a.interval.tolist() == list(range(256)) and a.queries.eq(27).all()
    assert a.length.ge(0).all() and a.length.max() == 1025
    for k in range(0, len(a), 32):
        assert a.length.tolist()[k : k + 16] == LENGTHS
    assert (
        a[["order_errors", "linearH_errors", "sorted_errors", "sortedH_errors"]]
        .eq(0)
        .all()
        .all()
    )
    # Explicit strings avoid converting the all-ones background or 64-bit keys to double.
    b = pd.read_csv(
        folder / "equivalence.csv", dtype={"expected_key": str, "actual_key": str}
    )
    assert len(b) == len(ARMS) * len(WINNERS) and set(b.method) == set(ARMS)
    assert not b.duplicated(["method", "frame"]).any() and b.notna().all().all()
    assert b.pixels.eq(1920 * 1080).all() and b.errors.eq(0).all()
    assert (b.expected_key == b.actual_key).all()
    assert b.groupby("frame").expected_key.nunique().eq(1).all()
    assert b.phase.eq("same").equals(b.frame.eq(10))
    assert b.phase.isin(["same", "wait", "update", "delta"]).all()
    for method, g in b.groupby("method"):
        assert g.frame.tolist() == list(range(len(WINNERS))), method
        keys = [int(key) for key in g.expected_key]
        for key, layer in zip(keys, WINNERS):
            if layer == -1:
                assert key == 2**64 - 1
            else:
                assert (key & 0xFFFFFFFF) == 2 * 128 * layer and 0 <= key < 2**64 - 1
        assert keys[8] != keys[9] and keys[9] == keys[10]
    summary = dict(
        intervals=len(a),
        empty=a.length.eq(0).sum(),
        fragments=a.length.sum(),
        insertion=a.length.between(2, 8).sum(),
        bitonic=a.length.between(9, 32).sum(),
        heapsort=a.length.gt(32).sum(),
        interval_queries=a.queries.sum(),
        gpu_query_checks=3 * a.queries.sum(),
        arms=len(ARMS),
        frames=len(WINNERS),
        method_frames=len(b),
        pixel_checks=b.pixels.sum(),
        mismatched_pixels=b.errors.sum(),
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    save(pd.DataFrame([summary]), out)
    print(pd.DataFrame([summary]).to_string(index=False))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("use Python without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=BASE / "equality")
    parser.add_argument("--out", type=Path, default=BASE / "derived/equality.csv")
    args = parser.parse_args()
    verify(args.folder, args.out)
