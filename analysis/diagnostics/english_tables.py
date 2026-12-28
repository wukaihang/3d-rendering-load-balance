"""Rebuild or verify the ten tables embedded in the English manuscript."""

import argparse
import re

import paper_tables as pt


def script(model, trace):
    return model + " " + trace


def render():
    zh = pt.render()
    translations = {
        "低": "slow",
        "中": "medium",
        "高": "rapid",
        "中频": "Medium",
        "不限": "None",
        "无": "—",
        "荷兰 HD": "REGIS HD",
        "荷兰 4K": "REGIS 4K",
        "瑞士 HD": "Swiss HD",
        "逐帧求和": "Total",
        "连续回放": "Continuous",
        "最大帧时": "Maximum",
    }

    def convert(tag, header, choose=None):
        rows = []
        for line in zh[tag].splitlines()[2:]:
            a = line.split("|")[1:-1]
            row = [c.strip() for c in a]
            if choose and not choose(row):
                continue
            for i, cell in enumerate(row):
                if cell in translations:
                    row[i] = translations[cell]
                elif cell.startswith(("REGIS ", "DGM ")):
                    model, trace = cell.split()
                    row[i] = script(model, translations[trace])
            rows.append(row)
        return pt.table(header, rows)

    tables = {}
    tables["visits"] = convert("VISIT4", "GPUs|List|List + H|Sorted|Sorted + H")
    tables["dwell"] = convert(
        "DWELL4", "L|Key|Sorted|Sort H|Key B|Key U|Sort H B|Sort H U"
    )
    tables["scale"] = convert(
        "CROSS4", "Scene|L|Key|List|List H|Sorted|Sort H|H wins", lambda x: x[1] != "1"
    )
    a = pt.data("primary")
    rows = []
    for item in a.itertuples():
        rows.append(
            [
                script(item.model, item.trace),
                *[
                    pt.fmt(getattr(item, k))
                    for k in ("V", "DU", "costV3", "incV", "fullID", "final")
                ],
                pt.pct(item.save_pct),
            ]
        )
    tables["primary"] = pt.table("Script|V|DU|Anchor|I|D|J|J vs V", rows)
    rows = []
    for item in a.itertuples():
        rows.append(
            [
                script(item.model, item.trace),
                pt.fmt(item.V_MB),
                pt.fmt(item.final_MB),
                pt.pct(item.byte_pct),
                pt.pct(item.extra_pct),
                f"{item.wins}/6",
                pt.fmt(item.redraw_mean, 3),
                pt.fmt(item.protocol_mean, 3),
            ]
        )
    tables["work"] = pt.table(
        "Script|V MB|J MB|Less traffic|J vs I|Wins|Redraw|Protocol", rows
    )
    key = pt.data("key_vs_id").set_index(["model", "trace", "batch"])
    rows = []
    for item in a.itertuples():
        row = [script(item.model, item.trace)]
        for batch in ["m4", "direct"]:
            m = key.loc[item.model, item.trace, batch]
            row.extend(
                [
                    pt.fmt(m["median"], 3),
                    f"[{pt.fmt(m.p25, 3)}, {pt.fmt(m.p75, 3)}]",
                    f"{int(m.wins)}/15",
                ]
            )
        rows.append(row)
    tables["id"] = pt.table("Script|m4|m4 IQR|Wins|Direct|Direct IQR|Wins", rows)
    b = pt.data("E2_best")
    v = pt.data("E2_264").set_index(["case", "cards", "method"])
    rows = []
    ix = b[b.within == 0].set_index(["case", "metric"])
    for k in pt.CASES:
        case = (
            k.replace("_", " ")
            if not k.startswith("REGIS_s") or k == "REGIS_slow"
            else pt.NAMES[k]
        )
        row = [case]
        for n in (1, 2, 4):
            row.append(pt.fmt(v.loc[k, n, "sortedH"].total))
        for metric in ("total", "peak"):
            w = ix.loc[k, metric]
            row.extend(
                [
                    f"{int(w.cards)} / {w.method}",
                    pt.fmt(w.value, 3 if metric == "peak" else 2),
                ]
            )
        rows.append(row)
    tables["cards"] = pt.table("Input|H 1|H 2|H 4|Best total|ms|Best max|ms", rows)
    tables["budget"] = convert(
        "BOUNDS24", "Input|ms cap|GB cap|Valid|GPUs / method|Total|Max|GB"
    )
    tables["loss"] = convert(
        "SCORE5", "Objective|Best|Within 1%|Over 2×|Mean loss|Worst|Case"
    )
    tables["failure"] = convert("FAILURES", "Case|Method|Total|Wall|B|U|P95|P99|Max")
    return tables


def apply(source):
    for k, table in render().items():
        pattern = f"<!-- auto EN_{k} -->.*?<!-- end EN_{k} -->"
        rep = f"<!-- auto EN_{k} -->\n\n{table}\n\n<!-- end EN_{k} -->"
        source, n = re.subn(pattern, lambda m, rep=rep: rep, source, flags=re.DOTALL)
        if n != 1:
            raise ValueError(f"{n} markers found for {k}")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    file = pt.DOC / "英文稿.md"
    s = file.read_text()
    out = apply(s)
    if args.write and out != s:
        file.write_text(out)
    if out != file.read_text():
        raise ValueError("English tables are stale")
    print("10 English tables verified")


if __name__ == "__main__":
    main()
