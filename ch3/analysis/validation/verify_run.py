"""Verify the sealed campaign and optionally rebuild every CSV from raw records on CPU."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse
import gzip
import json
import tempfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R("experiments")))
from snapshot import CAMPAIGN as C, sha, verify_campaign

BASE = R("results/tables")
T = C / "design"
S = C / "prediction"


def check(ok, label):
    if not ok:
        raise ValueError(label)


def collect(folder, suffix="rounds.csv.gz"):
    return pd.concat(
        [pd.read_csv(x) for x in sorted((C / folder).glob("*/" + suffix))],
        ignore_index=True,
    )


def validate():
    hashes = verify_campaign()
    info = json.loads((C / "freeze/design.json").read_text())
    lock = json.loads((S / "locked.json").read_text())
    for k, v in (lock["inputs"] | info["manifests"]).items():
        check(hashes[C / k / "checksums.sha256"] == v, k)
    check(
        lock["choices"] == sha(S / "forecast.csv")
        and lock["predictions"] == sha(S / "predictions.csv")
        and lock["algorithm"] == sha(R("src/clipping/cag_policy.py")),
        "prediction digests",
    )
    check(
        (C / "E4_E2/end.utc").read_text().strip()
        < lock["start"]
        < lock["utc"]
        < (C / "windows/start.utc").read_text().strip(),
        "prediction timing",
    )
    for name in ("E1", "E2", "E3", "E5", "E4_E2", "E4_E3", "E4_E5"):
        folder = C / name
        v = json.loads((folder / "provenance.json").read_text())
        check(
            v["design"] == hashes[C / "freeze/checksums.sha256"]
            and info["host"] == v["host"],
            name,
        )
        if name.endswith(("E3", "E5")):
            check(
                v["prediction"] == hashes[S / "checksums.sha256"]
                and lock["utc"] < (folder / "start.utc").read_text().strip(),
                name,
            )
        check(
            all(not x.read_text().strip() for x in folder.glob("*/concurrent.txt")),
            name + " concurrent log",
        )
    sys.path.insert(0, str(R("src/clipping")))
    import cag_policy as policy

    with tempfile.TemporaryDirectory() as tmp:
        policy.fit(collect("E2"), collect("E4_E2", "sequences.csv.gz"), tmp)
        for key in ["same_path", "training", "residual15", "predictions", "forecast"]:
            name = key + ".csv"
            check((Path(tmp) / name).read_bytes() == (S / name).read_bytes(), name)
    print(
        "All checksums, lock timing and byte-identical E2-only forecast: passed",
        flush=True,
    )


def same(data, path):
    b = data.to_csv(index=False, float_format="%.15g").encode()
    check(gzip.decompress(path.read_bytes()) == b, path)


def deep():
    import cag_reduce as reduce
    import cag_resource as resource

    blocks = pd.read_csv(T / "blocks.csv", keep_default_na=False)
    for name, n, nr in (
        ("E5", 72, 41472),
        ("E1", 90, 2880),
        ("E3", 32, 2048),
        ("E2", 11, 9792),
    ):
        rows = blocks[blocks.source == name]
        check(
            len(rows) == n
            and set(rows.block) == {x.name for x in (C / name).iterdir() if x.is_dir()},
            name,
        )
        count = 0
        for line in rows.itertuples():
            d = C / name / line.block
            for key, table in zip(
                ("rounds", "events", "work"),
                reduce.summarize_block(
                    d / line.block,
                    T,
                    name,
                    line.model,
                    [t for t in (line.first, line.second) if t],
                ),
                strict=True,
            ):
                same(table, d / (key + ".csv.gz"))
                if key == "rounds":
                    count += len(table)
        check(count == nr, name)
        print(name, n, "blocks,", nr, "rounds,", nr * 180, "frames exact", flush=True)
    for source, n in (("E5", 5184), ("E3", 768), ("E2", 1512)):
        seq = 0
        jobs = []
        for d in sorted((C / ("E4_" + source)).glob("part*")):
            m = pd.read_csv(d / "resources.jobs.csv", keep_default_na=False)
            check(
                all(
                    row.devices == ",".join(str(j) for j in range(row.cards))
                    for row in m.itertuples()
                ),
                "device mask",
            )
            jobs.append(m)
            for key, table in zip(
                ("sequences", "cards"),
                resource.reduce_chunk(d / "resources"),
                strict=True,
            ):
                same(table, d / (key + ".csv.gz"))
            seq += len(m)
        expected = pd.read_csv(
            T / ("E4_order_" + source + ".csv"), keep_default_na=False
        )
        check(
            seq == n
            and pd.concat(jobs, ignore_index=True)[expected.columns].equals(expected),
            source,
        )
        print("E4_" + source, seq, "jobs exactly match", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    validate()
    if args.deep:
        deep()
