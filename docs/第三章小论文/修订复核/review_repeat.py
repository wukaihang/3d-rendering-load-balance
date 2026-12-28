"""Internal sensitivity check of the earlier reviewer's sealed EPYC repeat.

This optional check writes only internal review statistics. The original research
tables and predictions never use this file. No archive member is executed.
"""

import argparse
import gzip
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import reduce_evidence as r

ARCHIVE_HASH = "0053487712973faedac3a9c7b0b75911fe7798dc9a94c295ff04572a5cc00d37"
PREFIX = "cag-review-evidence/"


def calculate(arc):
    r.check(r.sha(arc.read_bytes()) == ARCHIVE_HASH, "archived review checksum")
    result = []
    z = ZipFile(arc)
    checks = {
        str(Path(k)): digest
        for digest, k in [
            v.split(maxsplit=1) for v in z.read(PREFIX + "REVIEW.sha256").decode().splitlines()
        ]
    }

    def member(k):
        key = "rerun/" + k
        b = z.read(PREFIX + key)
        r.check(r.sha(b) == checks[key], key)
        return b

    def match(k):
        a, b = member(k), r.raw(r.MAJOR / k)
        r.check(a == b, k)

    for folder in ("m4", "height", "unseen"):
        match(folder + "/sources.sha256")
        r.check(b"EPYC 7413" in member(folder + "/cpu.txt"), folder)
    match("unseen/forecast.csv")
    forecast = r.frame(r.MAJOR / "unseen/forecast.csv").set_index("trace")
    for folder, stem, count, length in [
        ("m4", "control_fresh", 3, 180),
        ("m4", "control_cross", 2, 180),
        ("height", "parallel", 10, 360),
        ("unseen", "height", 32, 180),
    ]:
        path = folder + "/" + stem
        match(path + ".trace.csv")
        keys = ["trace", "round", "method"]
        f = pd.read_csv(BytesIO(gzip.decompress(member(path + ".csv.gz"))))
        f = f.loc[f["round"] > 0]
        ref = r.frame(r.MAJOR / (path + ".csv.gz"))
        ref = ref.loc[ref["round"] > 0]
        r.check(
            len(f) == count * length * 6 * 6
            and f.ms.gt(0).all()
            and f[["wrong", "mask_errors"]].eq(0).all().all(),
            path,
        )
        index = keys + ["frame"]
        r.check(f[index].equals(ref[index]) and not f.duplicated(index).any(), path)
        more = ["phase", "payload", "index", "control"]
        stable = f.method != "costV3"
        r.check(
            f.loc[stable, more].equals(ref.loc[stable, more]),
            "equal operations for fixed protocols",
        )
        g = f.groupby(keys)
        rw = g.ms.agg(total="sum", peak="max")
        for q in (95, 99):
            rw[f"p{q}"] = g.ms.quantile(q / 100)
        t = r.events(r.MAJOR / (path + ".trace.csv"), f.trace.unique(), length)
        comb = f.merge(t, on=["trace", "frame"], validate="many_to_one")
        rw["B"] = comb[comb.start].groupby(keys).ms.mean()
        rw["U"] = comb[~comb.start].groupby(keys).ms.mean()
        rw["gap"] = (
            comb[comb.start].groupby(keys).ms.min() - comb[~comb.start].groupby(keys).ms.max()
        )
        w = pd.read_csv(BytesIO(member(path + ".wall")), names=[*keys, "wall"]).set_index(keys)
        r.check(w.index.is_unique and set(w.index) == set(rw.index) and w.wall.gt(0).all(), path)
        rw["wall"] = w.wall
        for trace, b in rw.groupby(level="trace"):
            x = b.droplevel("trace")
            table = x.groupby("method").median()
            y = x.total.unstack("method")
            item = {"batch": path, "trace": trace, "iterations": len(b), "rows": len(b) * length}
            if folder == "m4":
                draw = (y.V - y.incV + y.fullID - y.final) / 2
                link = (y.V - y.fullID + y.incV - y.final) / 2
                result.append(
                    {
                        **item,
                        "metric": "total",
                        "V": y.V.median(),
                        "joint": y.final.median(),
                        "saved_pct": 100 * (1 - y.final / y.V).median(),
                        "extra_pct": 100 * (1 - y.final / y.incV).median(),
                        "joint_wins": int((y.final < y.incV).sum()),
                        "redraw_ms": draw.mean(),
                        "protocol_ms": link.mean(),
                        "redraw_larger": int((draw > link).sum()),
                    }
                )
            elif folder == "height":
                result.append(
                    {
                        **item,
                        "metric": "total",
                        "joint": y.final.median(),
                        "sorted": y.sorted.median(),
                        "sortedH": y.sortedH.median(),
                        "wins": int((y.sortedH < y.final).sum()),
                        "bound_B": table.loc["sortedH", "B"],
                        "bound_U": table.loc["sortedH", "U"],
                        "joint_B": table.loc["final", "B"],
                        "joint_U": table.loc["final", "U"],
                    }
                )
            else:
                choice = forecast.loc[trace, "choice"]
                gaps = x.loc[
                    x.index.get_level_values("method").isin(["list", "sorted", "sortedH"]), "gap"
                ]
                for met in r.METRICS:
                    a = table[met]
                    result.append(
                        {
                            **item,
                            "metric": met,
                            "choice": choice,
                            "minimum": a.min(),
                            "observed": a[choice],
                            "best": a.idxmin(),
                            "match": a[choice] == a.min(),
                            "loss": 100 * (a[choice] / a.min() - 1),
                            "n_mixed": gaps.notna().sum(),
                            "n_separated": gaps.gt(0).sum(),
                        }
                    )
    z.close()
    return pd.DataFrame(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    d = calculate(args.archive)
    f = Path(__file__).with_name("预审复算.csv")
    buf = d.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
    if args.write and (not f.exists() or f.read_bytes() != buf):
        f.write_bytes(buf)
    r.check(f.is_file() and f.read_bytes() == buf, f)
    for met, sub in d[d.batch == "unseen/height"].groupby("metric"):
        print(
            met,
            len(sub),
            int(sub.match.astype(bool).sum()),
            sub.loss.mean(),
            sub.loss.max(),
            sub.loss.gt(100).sum(),
        )
    print(
        d[d.batch.str.startswith("m4")][
            [
                "batch",
                "trace",
                "saved_pct",
                "extra_pct",
                "joint_wins",
                "redraw_ms",
                "protocol_ms",
                "redraw_larger",
            ]
        ].to_string(index=False)
    )
    print(
        d[d.batch.eq("height/parallel") & d.trace.str.startswith("z4")][
            ["trace", "joint", "sorted", "sortedH", "wins"]
        ].to_string(index=False)
    )
    f = d[(d.batch == "unseen/height") & (d.metric == "total")]
    print("mixed", f.n_mixed.sum(), "separated", f.n_separated.sum())


if __name__ == "__main__":
    main()
