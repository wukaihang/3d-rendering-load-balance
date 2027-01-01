"""Build the thesis chapter, appendix, literature study and reproduction guide.

This is a documentation-only extension to the existing typesetter. Run from
the project root. With --vector, pass the SVG output directory from draw.py.
"""

import argparse
import re
import shutil
import tempfile
from pathlib import Path

import matplotlib
import typst

ROOT = Path(__file__).resolve().parents[2]
CH3 = ROOT / "ch3"
import manuscript as m

STUDY = "调研与创新性评价"
DOC = m.DOC
PROFILES = {
    STUDY: "文献调研与方法论证",
    "第三章": "第三章",
    "第三章配套附录": "第三章配套附录",
    "复现说明": "实验复现",
    "实验版本清单": "版本与证据",
}
m.PREFIX.update(PROFILES)


def manuscript(stem):
    if stem in {"复现说明", "实验版本清单"}:
        s = (CH3 / "docs" / (stem + ".md")).read_text()
    elif stem == STUDY:
        p = CH3 / "docs/literature"
        s = (p / (stem + ".md")).read_text().rstrip()
        evidence = (p / "证据复核.md").read_text()
        evidence = evidence.replace("# 方法论证的证据复核", "## 附录　证据复核", 1)
        evidence = re.sub(r"^## (\d+)　", r"### A.\1　", evidence, flags=re.MULTILINE)
        refs = (DOC / "第三章.md").read_text().split("## 本章参考文献")[1]
        cited = {int(k) for k in re.findall(r"\[(\d+)\]", s)}
        entries = {
            int(x[1]): x[0] for x in re.finditer(r"^\[(\d+)\] .+$", refs, re.MULTILINE)
        }
        if not set(range(27, 42)).issubset(cited):
            raise ValueError("Missing new references")
        newer = "\n\n".join(entries[k] for k in sorted(cited) if k >= 27)
        older = "\n\n".join(entries[k] for k in sorted(cited) if k < 27)
        s += f"\n\n{evidence}\n\n## 新增文献\n\n{newer}\n\n### 本报告引用的原稿文献\n\n{older}\n"
        s = s.replace("详见[证据复核第 6 节](证据复核.md)。", "详见附录 A.6。")
        s = s.replace("等于第 5 节两端", "等于附录 A.5 两端")
    else:
        s = (DOC / (stem + ".md")).read_text()
    s = re.sub(r"<!-- (?:auto|end) \w+ -->\n\n?", "", s)
    return m.no_relative_links(s)


def make_web(s, stem, out):
    m.make_html(s, stem, out)
    f = out / (stem + ".html")
    html = f.read_text()
    html = html.replace(
        "</style>",
        "math[display=block]{overflow-x:auto;max-width:100%} a:focus-visible{outline:2px solid #006761} </style>",
    )
    f.write_text(html)


def make_word(s, stem, out):
    m.make_docx(s, stem, out)


def typesetting(s, stem):
    raw = m.pandoc(s, "typst", []).decode()
    raw = raw.replace(
        "#strong[本章符号表]",
        "#pagebreak(weak:true)\n#strong[本章符号表]",
        1,
    )
    raw = re.sub(r"^<[^>]+>\n", "", raw, flags=re.MULTILINE)
    raw = raw.replace("diameter", "emptyset")
    tables = iter(m.raw_tables(s))

    def tabular(match):
        c = next(tables)
        cols = ", ".join(f"{r:.7f}fr" for r in m.proportions(c))
        body = re.sub(r"columns: [^\n]+", f"columns: ({cols}),", match[1])
        if cols not in body:
            raise ValueError("Missing table geometry")
        body = body.replace("table.hline(),", "table.hline(stroke:.36pt+rule),")
        body = body.replace(
            "table.header(", "table.hline(stroke:.8pt+ink),\n    table.header("
        )
        fs = 8.75 if len(c[0]) < 8 else 8.3 if len(c[0]) <= 9 else 7.98
        if "精确更新" in c[0]:
            fs = 8.15
        if any("四分位区间" in h for h in c[0]):
            fs = 7.95
        if len(c[0]) > 7 and any("仅重绘" in h and "MB" in h for h in c[0]):
            fs = 7.82
        return f"#tab({fs}pt)[#table(" + body + "    table.hline(stroke:.7pt+ink),\n)]"

    raw = re.sub(
        r"#figure\(\s*align\(center\)\[#table\((.*?)\)\]\s*, kind: table\s*\)",
        tabular,
        raw,
        flags=re.DOTALL,
    )
    if next(tables, None) is not None or "#figure(" in raw:
        raise ValueError(f"{stem}: unparsed table")
    raw = re.sub(
        r"^(#strong\[(?:表 |Table |复核表 )(?:[A-Z]|\d).*?)$",
        r"#tcap[\1]",
        raw,
        flags=re.MULTILINE,
    )

    def plot(match):
        path = match[1]
        size = {"dirty": 83, "paired_runs": 80, "protocol": 92}.get(Path(path).stem, 98)
        return f'#illustration("{path}",{size}%)[{match[2]}]'

    raw = re.sub(
        r'^#box\(image\("([^"]+)"\)\)\s*\n(#strong\[(?:图 |Figure ).*?)$',
        plot,
        raw,
        flags=re.MULTILINE,
    )
    if "#box(image" in raw or raw.count("#illustration(") != s.count("!["):
        raise ValueError(f"{stem}: unparsed figure")
    raw = re.sub(r"^(\\\[\d+\\\] .+?)$", r"#refitem[\1]", raw, flags=re.MULTILINE)
    raw = re.sub(
        r"(?m)^(== (?:参考文献|本章参考文献|References))$",
        r"#pagebreak(weak:true)\n\1",
        raw,
    )
    template = (ROOT / "tools/paper/paper.typ").read_text()
    template = template.replace("@@TITLE@@", s.splitlines()[0][2:]).replace(
        "@@LABEL@@", PROFILES[stem]
    )
    if stem == STUDY:
        template = template.replace(
            "leading:.67em,spacing:.80em", "leading:.56em,spacing:.75em"
        )
        template = template.replace(
            "size:10.4pt,font:serif", "size:10.15pt,font:serif"
        ).replace("y:3.75pt", "y:3.5pt")
        for heading in [
            "== 3　",
            "=== 4.3　",
            "== 6　",
            "== 附录　",
            "=== A.4　",
            "=== A.6　",
            "=== A.7　",
            "== 新增文献",
        ]:
            raw = raw.replace(heading, "#pagebreak(weak:true)\n" + heading)
    if stem in ["复现说明", "实验版本清单"]:
        template = template.replace(
            "leading:.67em,spacing:.80em", "leading:.54em,spacing:.67em"
        )
        template = template.replace("y:3.75pt", "y:3.1pt")
    if stem in [STUDY, "第三章"]:
        template = template.replace("size:9.15pt,lang:", "size:9.6pt,lang:").replace(
            "above:3.4pt,below:3.4pt", "above:4.7pt,below:4.7pt"
        )
    if stem == "第三章":
        # Keep the references on two predictable pages and retain enough line
        # spacing for the DOI links. Break only at the start of an entry.
        raw = raw.replace(
            r"#refitem[\[22\]", "#pagebreak(weak:true)\n" + r"#refitem[\[22\]"
        )
        template = template.replace("size:9.6pt,lang:", "size:10pt,lang:")
        template = template.replace(
            "above:4.7pt,below:4.7pt", "above:6.7pt,below:6.7pt"
        )
        template = template.replace(
            "leading:.45em,justify:false", "leading:.52em,justify:false"
        )
    if stem == "第三章":
        tag = "== 3.6　"
        raw = raw.replace(tag, "#pagebreak(weak:true)\n" + tag)
    return template + "\n" + raw


def make_pdf(s, stem, args):
    typ = typesetting(s, stem)
    with tempfile.TemporaryDirectory() as w:
        tmp = Path(w)
        paths = [
            str(args.font_dir),
            str(Path(matplotlib.get_data_path()) / "fonts" / "ttf"),
        ]
        for rel in re.findall(r'#illustration\("([^"]+)"', typ):
            dest = tmp / rel
            src = m.DOC / rel
            if args.vector and src.stem in {
                "cache",
                "cache_dwell",
                "cards",
                "overview",
                "pairs",
                "selection_losses",
                "stale",
            }:
                src = (
                    args.vector / "zh" / src.name
                ).with_suffix(".svg")
                dest = dest.with_suffix(".svg")
                typ = typ.replace(
                    '"' + rel + '"',
                    '"' + Path(rel).with_suffix(".svg").as_posix() + '"',
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
        src = tmp / "paper.typ"
        src.write_text(typ)
        if args.debug:
            (args.out / (stem + ".typ")).write_text(typ)
        buf, warnings = typst.compile_with_warnings(
            str(src), root=str(tmp), font_paths=paths, timestamp=1798443010
        )
        if warnings:
            raise ValueError([str(k) for k in warnings[:10]])
        (args.out / (stem + ".pdf")).write_bytes(buf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--font-dir", type=Path, required=True)
    parser.add_argument("--vector", type=Path)
    parser.add_argument(
        "--figures", type=Path, help="directory named figures with regenerated plots"
    )
    parser.add_argument("--only", nargs="+", choices=list(PROFILES))
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=["docx", "pdf", "html"],
        default=["docx", "pdf", "html"],
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if ROOT != Path.cwd():
        parser.error("Use the project root as working directory")
    args.out.mkdir(parents=True, exist_ok=True)
    m.verify_text()
    if args.figures:
        if args.figures.name != "figures" or not args.figures.is_dir():
            parser.error("--figures must point to a figures/ directory")
        m.DOC = args.figures.resolve().parent
    for stem in args.only or PROFILES:
        text = manuscript(stem)
        for fmt, build in [("html", make_web), ("docx", make_word)]:
            if fmt in args.formats:
                build(text, stem, args.out)
        if "pdf" in args.formats:
            make_pdf(text, stem, args)
        print(
            stem,
            len(m.raw_tables(text)),
            "tables",
            text.count("!["),
            "figures",
            args.formats,
            flush=True,
        )


if __name__ == "__main__":
    main()
