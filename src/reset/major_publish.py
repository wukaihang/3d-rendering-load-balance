"""Generate the standalone thesis chapter and portable publication files.

Usage from repository root
  python3 src/reset/major_publish.py --write-chapter
  python3 src/reset/major_publish.py --out /tmp/exports --font-dir /path/to/cjk
The Markdown files remain the sources of truth. No network access.
"""

from pathlib import Path
import base64, argparse, re, subprocess, tempfile, shutil, unicodedata, io
from html import escape

DOC = Path("docs/第三章小论文")
PAPER = DOC / "中文稿.md"
CHAPTER = DOC / "第三章.md"
APPENDIX = DOC / "第三章配套附录.md"
MANUSCRIPTS = ["中文稿", "第三章", "审稿回复", "补充材料", "第三章配套附录", "复现说明", "实验版本清单"]
PREFIX = {
    "中文稿": "研究论文",
    "第三章": "第三章",
    "审稿回复": "逐条答复",
    "补充材料": "补充材料",
    "复现说明": "实验复现",
    "实验版本清单": "版本与溯源",
    "第三章配套附录": "第三章附录",
}


def crossrefs(body):
    tables = re.findall(r"^\*\*表 ([A-D]|\d+[a-z]?)　", PAPER.read_text(), re.M)
    assert len(set(tables)) == len(tables) >= 20
    lookup = {name: f"表 3-{idx}" for idx, name in enumerate(tables, 1)}
    body = re.sub(r"(?<![序列性整])表 ([A-D]|\d+[a-z]?)(?![a-zA-Z0-9])", lambda m: lookup[m.group(1)], body)
    body = re.sub(r"(?<!视)图 ([1-9])(?!\d)", r"图 3-\1", body)
    body = re.sub(r"第 (\d+(?:\.\d+)?) 节", r"第 3.\1 节", body)
    return re.sub(r"<!-- (?:auto|end) \w+ -->\n\n?", "", body)


def appendix():
    body = (DOC / "补充材料.md").read_text()
    body = body.replace("# 补充材料\n", "# 第三章配套附录\n", 1)
    body = re.sub(r"^## ([A-Z])　", r"## 附录 \1　", body, flags=re.M)
    return crossrefs(body)


def chapter():
    text = PAPER.read_text()
    title = text.splitlines()[0][2:]
    body = text[text.index("## 1　") :]
    body, refs = body.split("## 参考文献")
    body = re.sub(r"^([#]{2,3}) (\d+(?:\.\d+)?)　", r"\1 3.\2　", body, flags=re.M)
    body = re.sub(r"命题 (\d)、(\d)", r"命题 3.\1、3.\2", body)
    body = re.sub(r"命题 (\d)(?![.\d])", r"命题 3.\1", body)
    body = crossrefs(body)
    body = (
        body.replace("本文", "本章")
        .replace("## 3.1　引言", "## 3.1　研究背景与问题")
        .replace("## 3.7　结论", "## 3.7　本章小结")
    )
    body = body.replace("补充材料 ", "配套附录 ").replace("](补充材料.md)", "](第三章配套附录.md)")
    return "# 第三章　" + title + "\n\n" + body + "## 本章参考文献" + refs


def no_relative_links(s):
    # PDF, Word and the offline HTML travel independently from the archive.
    # Preserve the titles but don't point readers to paths on the build host.
    return re.sub(r"(?<!!)\[([^\]\n]+)\]\((?!https?://)[^)]+\)", r"\1", s)


def pandoc(s, target, opts):
    import pypandoc

    program = pypandoc.get_pandoc_path()
    run = subprocess.run(
        [
            program,
            "-f",
            "markdown+tex_math_dollars+pipe_tables-implicit_figures",
            "-t",
            target,
            "--wrap=none",
            "--fail-if-warnings",
            *opts,
        ],
        cwd=DOC,
        input=s.encode(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if run.returncode:
        raise ValueError(run.stderr.decode())
    return run.stdout


def measure(s):
    s = s.strip().replace("`", "").replace("**", "")
    s = re.sub(r"\$[^$]+\$", "xx", s)
    return sum(1 if unicodedata.east_asian_width(c) in ("W", "F") else 0.54 for c in s)


def proportions(cells):
    n = len(cells[0])
    h = " ".join(cells[0])
    special = {
        "精确更新": [17, 10, 12, 12, 9, 6, 11, 23],
        "跨帧状态与辅助": [19, 38, 43],
        "本地计算": [22, 35, 43],
        "四分位区间": [12, 9, 9, 9, 9, 9, 30, 13],
        "无合格片元": [10, 10, 11, 11, 11, 25, 22],
        "较 V 少传": [12, 12, 10, 12, 10, 11, 10, 15, 8],
        "重复单元": [15, 16, 15, 17, 15, 11, 11],
        "最小 incV": [11, 18, 18, 17, 9, 9, 9, 9],
        "操作及切换": [15, 10, 10, 13, 16, 19, 17],
        "每帧清空": [14, 14, 11, 12, 10, 15, 11, 13],
        "连续仅重绘": [13, 10, 17, 11, 10, 10, 10, 19],
        "P95 仅重绘": [13, 10, 17, 11, 10, 10, 10, 19],
        "预测 额外": [8, 7, 10, 10, 10, 10, 11, 10, 14, 10],
        "四选一": [8, 7, 10, 10, 10, 11, 10, 11, 13, 10],
    }
    for item, prop in special.items():
        if item in h and len(prop) == n:
            return [q / sum(prop) for q in prop]
    size = []
    for c in zip(*cells, strict=True):
        mx = max([min(7.7, measure(c[0])), 3.1] + [min(21, measure(t)) for t in c[1:]])
        size.append(mx + 0.95)
    return [(0.8 * t / sum(size) + 0.2 / n) for t in size]


def raw_tables(text):
    blocks = re.findall(r"(?m)^\|[^\n]*\|\n\|[:| -]+\|(?:\n\|[^\n]+\|)+", text)
    tables = []
    for t in blocks:
        cells = [[s.strip() for s in r.strip("|").split("|")] for r in t.splitlines()]
        cells.pop(1)
        if any(len(r) != len(cells[0]) for r in cells):
            raise ValueError(cells[0])
        tables.append(cells)
    return tables


def verify_text():
    """Cross-check the two editions without a typesetter or application data."""
    paper = PAPER.read_text()
    supp = (DOC / "补充材料.md").read_text()
    response = (DOC / "审稿回复.md").read_text()
    assert CHAPTER.read_text() == chapter() and APPENDIX.read_text() == appendix(), (
        "regenerate the chapter after edits"
    )
    assert re.findall(r"^## M(\d+)　", response, re.M) == [str(i) for i in range(1, 11)]
    assert re.findall(r"^## ([A-Z])　", supp, re.M) == list("ABCDEFGHIJKLMNOPQRS")
    for src in MANUSCRIPTS:
        s = (DOC / (src + ".md")).read_text()
        assert not re.search(r"__[A-Z0-9_]+__|^<{7}|^>{7}|\ufffd", s, re.M), src
        assert s.count("```") % 2 == 0, src
    body, refs = paper.split("## 参考文献")
    ids = [int(i) for i in re.findall(r"^\[(\d+)\]", refs, re.M)]
    cited = {int(i) for group in re.findall(r"\[(\d+(?:,\d+)*)\]", body) for i in group.split(",")}
    assert ids == list(range(1, len(ids) + 1)) and cited == set(ids)
    assert re.findall(r"^\*\*图 (\d+)\*\*", body, re.M) == [str(i) for i in range(1, 9)]
    assert re.findall(r"^\*\*命题 (\d+)", body, re.M) == ["1", "2", "3"]
    assert re.findall(r"^### 5\.\d　RQ(\d)", body, re.M) == list("12345")
    for raw in (paper, supp):
        labels = re.findall(r"^\*\*表 (\S+)　", raw, re.M)
        assert len(labels) == len(set(labels)) == len(raw_tables(raw)), labels
    for idx, path in enumerate(re.findall(r"!\[[^\]]+\]\(([^)]+)\)", body)):
        assert (DOC / path).is_file(), (idx, path)
    labels = re.findall(r"^\*\*表 3-(\d+)　", chapter(), re.M)
    assert labels == [str(i + 1) for i in range(len(raw_tables(body)))]
    section_ids = set(re.findall(r"^###? (3\.\d+(?:\.\d+)?)　", chapter(), re.M))
    for s in (chapter(), appendix()):
        assert all(i in section_ids for i in re.findall(r"第 (\d+(?:\.\d+)*) 节", s))
        assert all(i in labels for i in re.findall(r"表 3-(\d+)", s))
        assert "补充材料.md" not in s and "<!-- auto" not in s
    print(
        "Validated both manuscript editions,",
        len(ids),
        "references,",
        len(labels),
        "main tables,",
        len(raw_tables(supp)),
        "supplementary tables and ten review responses",
    )


def make_pdf(s, stem, out, fonts, debug=False):
    import typst

    body = pandoc(s, "typst", []).decode()
    body = re.sub(r"^<[^>]+>\n", "", body, flags=re.M)
    # Stop Pandoc's generic reader converting the reserved empty set to a diameter symbol.
    body = body.replace("diameter", "emptyset")
    data = iter(raw_tables(s))

    def format_table(match):
        c = next(data)
        n = len(c[0])
        prop = proportions(c)
        cols = ", ".join(f"{r:.7f}fr" for r in prop)
        block = re.sub(r"columns: [^\n]+", f"columns: ({cols}),", match[1])
        assert cols in block
        block = block.replace("table.hline(),", "table.hline(stroke:.36pt+rule),")
        block = block.replace("table.header(", "table.hline(stroke:.8pt+ink),\n    table.header(")
        fs = 8.75 if n < 8 else 8.3 if n <= 9 else 7.98
        if "精确更新" in c[0]:
            fs = 8.15
        if any("四分位区间" in h for h in c[0]):
            fs = 7.95
        if n > 7 and any("仅重绘" in h and "MB" in h for h in c[0]):
            fs = 7.82
        return f"#tab({fs}pt)[#table(" + block + "    table.hline(stroke:.7pt+ink),\n)]"

    body = re.sub(
        r"#figure\(\s*align\(center\)\[#table\((.*?)\)\]\s*, kind: table\s*\)", format_table, body, flags=re.S
    )
    assert next(data, None) is None and "#figure(" not in body, stem
    body = re.sub(r"^(#strong\[表 (?:[A-Z]|\d).*?)$", r"#tcap[\1]", body, flags=re.M)

    def plot(match):
        path = match[1]
        width = {"dirty": 83, "occlusion": 80, "paired_review": 80, "protocol": 92}.get(Path(path).stem, 98)
        return f'#illustration("{path}",{width}%)[{match[2]}]'

    body = re.sub(r'^#box\(image\("([^"]+)"\)\)\s*\n(#strong\[图 .*?)$', plot, body, flags=re.M)
    assert "#box(image" not in body
    body = re.sub(r"^(\\\[\d+\\\] .+?)$", r"#refitem[\1]", body, flags=re.M)
    body = re.sub(r"(?m)^(== (?:本章)?参考文献)$", r"#pagebreak(weak:true)\n\1", body)
    typ = Path(__file__).with_name("major_paper.typ").read_text()
    if stem == "审稿回复":
        typ = typ.replace("leading:.67em,spacing:.80em", "leading:.57em,spacing:.70em")
    if stem == "实验版本清单":
        typ = typ.replace("leading:.67em,spacing:.80em", "leading:.56em,spacing:.68em").replace(
            "y:3.75pt", "y:3.1pt"
        )
    source = typ.replace("@@TITLE@@", s.splitlines()[0][2:]).replace("@@LABEL@@", PREFIX[stem]) + "\n" + body
    if debug:
        (out / (stem + ".typ")).write_text(source)
    with tempfile.TemporaryDirectory() as w:
        tmp = Path(w)
        shutil.copytree(DOC / "figures", tmp / "figures")
        path = tmp / "paper.typ"
        path.write_text(source)
        paths = [str(fonts)] if fonts else []
        # The mono typeface from matplotlib is used for shell commands.
        try:
            import matplotlib

            paths.append(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf"))
        except ImportError:
            pass
        compiled, warnings = typst.compile_with_warnings(
            str(path), root=str(tmp), font_paths=paths, timestamp=1798243200
        )
        if warnings:
            for a in warnings[:10]:
                print(a)
        (out / (stem + ".pdf")).write_bytes(compiled)


def make_html(s, stem, out):
    content = pandoc(s, "html5", ["--mathml", "--no-highlight"]).decode().replace("⌀", "∅")

    def embed(m):
        p = (DOC / m[1]).resolve()
        assert p.suffix == ".png" and p.is_relative_to((DOC / "figures").resolve())
        return 'src="data:image/png;base64,' + base64.b64encode(p.read_bytes()).decode() + '"'

    content = re.sub(r'src="([^"]+)"', embed, content)
    # Override the manuscript column widths for a scrollable offline reader.
    content = re.sub(r"<colgroup>.*?</colgroup>", "", content, flags=re.S)
    content = re.sub(r"<table[^>]*>", '<div class="scroll"><table>', content)
    content = content.replace("</table>", "</table></div>")
    content = re.sub(r"<p>(<strong>[图表] .*?)</p>", r'<p class="caption">\1</p>', content)
    toc = "".join(f'<a href="#{u}">{h}</a>' for u, h in re.findall(r'<h2 id="([^"]+)">([^<]+)</h2>', content))
    page = escape(s.splitlines()[0][2:])
    css = Path(__file__).with_name("major_paper.css").read_text()
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>{page}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>{css}</style></head>
<body id="top"><div class="layout"><aside>
<span>{PREFIX[stem]}</span><nav aria-label="目录">{toc}</nav>
<a href="#top">回到页首 ↑</a></aside><main>{content}</main></div></body></html>"""
    (out / (stem + ".html")).write_text(html)


def make_docx(s, stem, out):
    import docx
    from docx.shared import Cm, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT as VA
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    def add(parent, kind, **props):
        tag = OxmlElement("w:" + kind)
        for k, v in props.items():
            tag.set(qn("w:" + k), str(v))
        parent.append(tag)
        return tag

    # A literal slash, bare operator superscripts and unpaired bars can be
    # treated as syntax by formula editors when they import Office Math.
    word = s.replace("k^+", r"k^{\text{+}}").replace("L^*", r"L^{\text{*}}")
    word = re.sub(r"\|n_([xyz])\|", r"\\left|n_\1\\right|", word)
    doc = docx.Document(io.BytesIO(pandoc(word, "docx", [])))
    for symbol in doc.element.xpath(".//m:t"):
        if symbol.text == "\\":
            symbol.text = "∖"
        if symbol.text == "⌀":
            symbol.text = "∅"
    cp = doc.core_properties
    cp.title = s.splitlines()[0][2:]
    cp.subject = "多 GPU 增量可见性维护方法"
    cp.author = ""
    cp.last_modified_by = ""
    cp.comments = ""
    ink = "172C40"
    teal = "006761"
    dim = "40586A"
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.15)
    section.top_margin = section.bottom_margin = Cm(2.25)
    section.header_distance = section.footer_distance = Cm(1.05)
    width = section.page_width - section.left_margin - section.right_margin

    def font(obj, size=10.5, latin="Times New Roman", cjk="宋体", color=ink, bold=None):
        obj.font.name = latin
        obj.font.size = Pt(size)
        obj.font.color.rgb = RGBColor.from_string(color)
        if bold is not None:
            obj.font.bold = bold
        names = obj._element.get_or_add_rPr().get_or_add_rFonts()
        for key in ["eastAsiaTheme", "asciiTheme", "hAnsiTheme", "cstheme"]:
            names.attrib.pop(qn("w:" + key), None)
        names.set(qn("w:eastAsia"), cjk)
        names.set(qn("w:hint"), "eastAsia")

    def box(p, bottom=True):
        node = add(p._p.get_or_add_pPr(), "pBdr")
        add(node, "bottom" if bottom else "top", val="single", sz="5", space=4, color="9FB5BA")

    p = section.header.paragraphs[0]
    font(p.add_run("多 GPU 增量可见性维护方法     /     " + PREFIX[stem]), 9, "Arial", "黑体", dim)
    box(p)
    p = section.footer.paragraphs[0]
    p.alignment = Align.RIGHT
    box(p, False)
    for k in ("PAGE", "NUMPAGES"):
        if k == "NUMPAGES":
            font(p.add_run("  /  "), 9, "Arial", "黑体", dim)
        fld = add(p._p, "fldSimple", instr=k)
        t = add(add(fld, "r"), "t")
        t.text = "1"
    for name in ["Normal", "Body Text", "First Paragraph", "Compact"]:
        st = doc.styles[name]
        font(st)
        pf = st.paragraph_format
        pf.line_spacing = 1.19 if stem == "审稿回复" else 1.27
        pf.space_after = Pt(5)
        pf.space_before = Pt(0)
        pf.widow_control = True
        pf.alignment = Align.JUSTIFY
    for level, size in enumerate((16, 14, 12), 1):
        st = doc.styles["Heading " + str(level)]
        font(st, size, "Arial", "黑体", teal if level == 3 else ink, True)
        pf = st.paragraph_format
        pf.line_spacing = 1.18
        pf.space_before = Pt(12 if level != 1 else 2)
        pf.space_after = Pt(8)
        pf.keep_with_next = True
        pf.keep_together = True
        pf.alignment = Align.CENTER if level == 1 else Align.LEFT
    if "Verbatim Char" in doc.styles:
        font(doc.styles["Verbatim Char"], 9.1, "Consolas", "等线", dim)
    if "Source Code" in doc.styles:
        st = doc.styles["Source Code"]
        font(st, 9.0, "Consolas", "等线", dim)
        st.paragraph_format.line_spacing = 1.13
        st.paragraph_format.space_before = Pt(4)
        st.paragraph_format.space_after = Pt(6)
    for sh in doc.inline_shapes:
        ratio = sh.height / sh.width
        sh.width = int(width * 0.969)
        sh.height = int(sh.width * ratio)
    for p in doc.paragraphs:
        t = p.text.strip()
        pf = p.paragraph_format
        if p._p.xpath(".//w:drawing"):
            pf.keep_with_next = True
            pf.space_after = Pt(2)
            pf.alignment = Align.CENTER
        elif re.match(r"^(图|表) (?:[A-Z]|[0-9])", t):
            pf.keep_with_next = t.startswith("表")
            pf.keep_together = True
            pf.alignment = Align.JUSTIFY
            pf.line_spacing = 1.13
            pf.space_before = Pt(7 if t.startswith("表") else 0)
            pf.space_after = Pt(4 if t.startswith("表") else 7)
            for run in p.runs:
                font(run, 9.3, color=dim)
        elif re.match(r"^\[\d+\]", t):
            pf.line_spacing = 1.0
            pf.keep_together = True
            pf.space_after = Pt(2.1)
            pf.alignment = Align.LEFT
            for run in p.runs:
                font(run, 9.0)
            for link in p.hyperlinks:
                for run in link.runs:
                    font(run, 9.0, color=teal)
        elif t in ["参考文献", "本章参考文献"]:
            pf.page_break_before = True
        elif p.style.name == "Source Code":
            pf.keep_together = True
            pf.alignment = Align.LEFT
            add(p._p.get_or_add_pPr(), "shd", fill="F2F6F7")
        elif (
            p.style.name in ["Body Text", "First Paragraph"]
            and stem == "第三章"
            and t
            and not t.startswith(("命题 ", "证明", "算法 "))
        ):
            pf.first_line_indent = Pt(21)
    for tb, rows in zip(doc.tables, raw_tables(s), strict=True):
        n = len(rows[0])
        fs = 9.0 if n < 6 else 8.5 if n < 9 else 8.0
        if "精确更新" in rows[0] or n > 9:
            fs = 7.8
        dims = [int(r * width) for r in proportions(rows)]
        tb.autofit = False
        prop = tb._tbl.tblPr
        for elm in ("tblCellMar", "tblBorders", "tblLook"):
            for node in prop.findall(qn("w:" + elm)):
                prop.remove(node)
        mar = add(prop, "tblCellMar")
        for side in ("left", "right", "top", "bottom"):
            add(mar, side, type="dxa", w=40 if side in ("left", "right") else 45)
        borders = add(prop, "tblBorders")
        for side in ("top", "bottom", "left", "right", "insideH", "insideV"):
            add(borders, side, val="single" if side in ("top", "bottom") else "nil", sz=8, color=dim)
        for col, w in zip(tb.columns, dims, strict=True):
            col.width = w
        for r, row in enumerate(tb.rows):
            trp = row._tr.get_or_add_trPr()
            add(trp, "cantSplit")
            if r == 0:
                add(trp, "tblHeader")
            for j, (cell, w) in enumerate(zip(row.cells, dims, strict=True)):
                cell.width = w
                cell.vertical_alignment = VA.CENTER
                add(
                    cell._tc.get_or_add_tcPr(),
                    "shd",
                    fill=("DFEBEF" if r == 0 else "F3F7F9" if not r % 2 else "FFFFFF"),
                )
                for p in cell.paragraphs:
                    pf = p.paragraph_format
                    pf.alignment = Align.LEFT if (j == 0 or n < 4 or len(p.text) > 12) else Align.CENTER
                    pf.space_before = Pt(0)
                    pf.space_after = Pt(0)
                    pf.keep_with_next = r < len(rows) - 1 and len(rows) <= 20
                    pf.keep_together = True
                    pf.line_spacing = 1.02
                    for run in p.runs:
                        font(run, fs, "Arial", "等线", ink, r == 0)
    artifact = out / (stem + ".docx")
    doc.save(artifact)
    test = docx.Document(artifact)
    assert len(test.inline_shapes) == s.count("![") and len(test.tables) == len(raw_tables(s))
    if stem in {"第三章", "中文稿"}:
        assert len(test.element.xpath(".//m:oMath")) >= 130
        assert len(test.inline_shapes) == 8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--font-dir", type=Path)
    parser.add_argument("--write-chapter", action="store_true")
    parser.add_argument("--check", action="store_true", help="check the document sources without exporting")
    parser.add_argument("--debug", action="store_true", help="also retain intermediate Typst files")
    parser.add_argument("--only", nargs="+", choices=MANUSCRIPTS)
    parser.add_argument(
        "--formats", nargs="+", choices=["pdf", "html", "docx"], default=["pdf", "html", "docx"]
    )
    args = parser.parse_args()
    if args.write_chapter:
        CHAPTER.write_text(chapter())
        APPENDIX.write_text(appendix())
    if not args.out and not args.write_chapter and not args.check:
        parser.error("pass --check, --out or --write-chapter")
    verify_text()
    if not args.out:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    for stem in args.only or MANUSCRIPTS:
        if stem == "第三章" and CHAPTER.read_text() != chapter():
            raise ValueError("The chapter is out of sync. Use --write-chapter after review.")
        if stem == "第三章配套附录" and APPENDIX.read_text() != appendix():
            raise ValueError("The appendix is out of sync. Use --write-chapter after review.")
        s = no_relative_links((DOC / (stem + ".md")).read_text())
        s = re.sub(r"<!-- (?:auto|end) \w+ -->\n\n?", "", s)
        if re.search(r"__[A-Z0-9_]+__", s):
            raise ValueError("unfilled table in " + stem)
        if "html" in args.formats:
            make_html(s, stem, args.out)
        if "docx" in args.formats:
            make_docx(s, stem, args.out)
        if "pdf" in args.formats:
            make_pdf(s, stem, args.out, args.font_dir, args.debug)
        print(stem, len(raw_tables(s)), "tables", s.count("!["), "figures", args.formats)


if __name__ == "__main__":
    main()
