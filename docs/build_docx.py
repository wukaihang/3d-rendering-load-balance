"""Build a sectioned Word document and populate the TOC with the PDF pagination."""

import re
import subprocess
import sys
import zipfile
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from build_thesis import CITATION, DOCS, ROOT
from build_thesis import main as assemble
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.text.paragraph import Paragraph
from lxml import etree

sys.path.insert(0, str(ROOT / "tools/paper"))
import manuscript as m

BUILD = ROOT / "build/docs"
STEM = "硕士学位论文"
OUTPUT = DOCS / (STEM + ".docx")
TITLE = "多 GPU 服务器上交互式地质模型的可见性维护与视图调度研究"
WIDTH = Cm(15)


def add(parent, kind, **attrs):
    child = OxmlElement("w:" + kind)
    for k, v in attrs.items():
        child.set(qn("w:" + k), str(v))
    parent.append(child)
    return child


def font(item, size, cjk="宋体", bold=None):
    item.font.name = "Times New Roman"
    item.font.size = Pt(size)
    item.font.color.rgb = RGBColor.from_string("000000")
    if bold is not None:
        item.font.bold = bold
    prop = item._element.get_or_add_rPr()
    names = prop.get_or_add_rFonts()
    for key in ("eastAsiaTheme", "asciiTheme", "hAnsiTheme", "cstheme"):
        names.attrib.pop(qn("w:" + key), None)
    names.set(qn("w:eastAsia"), cjk)


def layout(p, height=20, indent=0, align=Align.JUSTIFY, before=0, after=0):
    pf = p.paragraph_format
    pf.alignment = align
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.first_line_indent = Pt(indent)
    pf.line_spacing = Pt(height)
    return pf


def field(p, instruction, result, size=10.5):
    add(p.add_run()._r, "fldChar", fldCharType="begin")
    add(p.add_run()._r, "instrText").text = " " + instruction + " "
    add(p.add_run()._r, "fldChar", fldCharType="separate")
    font(p.add_run(str(result)), size)
    add(p.add_run()._r, "fldChar", fldCharType="end")


def sections(doc, paragraphs, start, body):
    # Terminate each preceding section on its last content paragraph.
    master = doc.sections[0]
    for ref in master._sectPr.xpath("w:headerReference|w:footerReference"):
        master._sectPr.remove(ref)
    for attr in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(master, attr, Cm(3))
    master.header_distance = Cm(2.36)
    master.footer_distance = Cm(1.7)
    for i in [start, body]:
        sect = deepcopy(master._sectPr)
        for ref in sect.xpath("w:headerReference|w:footerReference"):
            sect.remove(ref)
        paragraphs[i - 1]._p.get_or_add_pPr().append(sect)
    doc.settings.odd_and_even_pages_header_footer = True
    add(doc.settings.element, "doNotAutoCompressPictures")
    for section, fmt in zip(doc.sections[1:], ["upperRoman", "decimal"]):
        num = OxmlElement("w:pgNumType")
        num.set(qn("w:fmt"), fmt)
        num.set(qn("w:start"), "1")
        section._sectPr.insert_element_before(num, "w:cols", "w:docGrid")
        for part in (
            section.header,
            section.even_page_header,
            section.footer,
            section.even_page_footer,
        ):
            part.is_linked_to_previous = False
            part.paragraphs[0].clear()
    main = doc.sections[2]
    for even, part in enumerate([main.header, main.even_page_header]):
        p = part.paragraphs[0]
        pf = layout(p, 16, align=Align.LEFT)
        pf.tab_stops.clear_all()
        pf.tab_stops.add_tab_stop(Cm(7.5), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(Cm(15), WD_TAB_ALIGNMENT.RIGHT)
        if even:
            field(p, "PAGE", 2)
        font(
            p.add_run("\t" + (TITLE if even else "中国地质大学（武汉）硕士学位论文")),
            10.5,
        )
        if not even:
            p.add_run("\t")
            field(p, "PAGE", 1)
        add(
            add(p._p.get_or_add_pPr(), "pBdr"),
            "bottom",
            val="single",
            sz=4,
            space=2,
            color="000000",
        )


def title_page(p, i):
    # First two pages follow the sample title pages. Tab stops align blank fields too.
    if i == 0:
        p.text = "学校代码：\t10491\t研究生学号："
    elif i == 3:
        p.text = "多 GPU 服务器上交互式地质模型的\n可见性维护与视图调度研究"
    elif 4 <= i <= 7:
        label, value = p.text.split("：")
        p.text = (
            (
                "姓\u2002\u2002\u2002\u2002\u2002\u2002名"
                if i == 4
                else "\u2002".join(label.split())
            )
            + "：\t"
            + value.strip()
        )
    elif i == 11:
        p.text = "Visibility Maintenance and View\nScheduling for Interactive Geological\nModels on a Multi-GPU Server"
    elif 12 <= i <= 14:
        label, value = p.text.split("：")
        p.text = "\t" + label + "：\t" + value.strip()
    sizes = [16, 26, 26, 22, 16, 16, 16, 16, 16, 16, 16, 22, 16, 16, 16, 16, 16]
    heights = [30, 39, 39, 33, 30, 30, 31, 34, 32, 30, 33, 33, 30, 30, 32, 32, 33]
    gaps = [0, 19, 10, 26, 66, 0, 0, 0, 78, 0, 0, 75, 60, 0, 0, 112, 0]
    pf = layout(p, heights[i], align=Align.CENTER, before=gaps[i])
    if i == 0:
        pf.alignment = Align.LEFT
        pf.left_indent = Pt(18)
        pf.tab_stops.add_tab_stop(Pt(109))
        pf.tab_stops.add_tab_stop(Pt(221))
    elif 4 <= i <= 7:
        pf.alignment = Align.LEFT
        pf.left_indent = Pt(91)
        pf.tab_stops.add_tab_stop(Pt(206))
    elif 12 <= i <= 14:
        pf.alignment = Align.LEFT
        pf.tab_stops.add_tab_stop(Pt(162), WD_TAB_ALIGNMENT.RIGHT)
        pf.tab_stops.add_tab_stop(Pt(172))
    pf.page_break_before = i == 9
    for run in p.runs:
        font(run, sizes[i], "黑体" if i == 3 else "宋体", i in (1, 2, 3, 11))


def base_document(source):
    BUILD.mkdir(parents=True, exist_ok=True)
    words = re.sub(
        r"\]\(figures/(ch[125]_\w+)\.svg\)", r"](../build/docs/\1.png)", source
    )
    inputs = [DOCS / name for name in re.findall(r"!\[.*?\]\((.+?)\)", words)]
    digest = sha256(words.encode())
    for name in inputs + [Path(m.__file__)]:
        digest.update(name.read_bytes())
    base = BUILD / (digest.hexdigest() + ".docx")
    if not base.exists():
        m.DOC = DOCS
        m.PREFIX[STEM] = STEM
        m.make_docx(words, STEM, BUILD)
        (BUILD / (STEM + ".docx")).replace(base)
    return Document(base)


def toc_entries(entries, headings, pages):
    assert len(entries) == len(headings), (len(entries), len(headings))
    for index, (p, target) in enumerate(zip(entries, headings, strict=True)):
        level = int(target.style.name[-1])
        name = f"Thesis_{index}"
        marker = add(target._p, "bookmarkStart", id=5000 + index, name=name)
        target._p.insert(1, marker)
        add(target._p, "bookmarkEnd", id=5000 + index)
        p.clear()
        pf = layout(p, 18, align=Align.LEFT, before=0)
        pf.left_indent = Pt(5 + (level - 1) * 10)
        pf.tab_stops.add_tab_stop(Cm(14.92), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        pf.keep_with_next = level == 1 and index < len(entries) - 5
        pf.keep_together = True
        if not index:
            add(p.add_run()._r, "fldChar", fldCharType="begin")
            add(p.add_run()._r, "instrText").text = r' TOC \o "1-3" \h \z \u '
            add(p.add_run()._r, "fldChar", fldCharType="separate")
        font(p.add_run(target.text + "\t"), 14, "宋体", False)
        field(p, "PAGEREF " + name + r" \h", pages.get(target.text, 1), 14)
        if index + 1 == len(entries):
            add(p.add_run()._r, "fldChar", fldCharType="end")


def display_equation(p):
    """Align the equation at the centre tab and its number at the right margin."""
    pf = layout(p, align=Align.CENTER, before=3, after=3)
    pf.line_spacing = 1.0
    pf.keep_together = True
    equations = p._p.xpath("./m:oMathPara/m:oMath")
    if len(equations) != 1:
        return
    math = equations[0]
    content = "".join(p._p.xpath(".//m:t/text()"))
    match = re.search(r"\([34]\.\d+\)$", content)
    if not match:
        if content.startswith("Et="):
            pf.keep_with_next = True
        return
    tag = match[0]
    removed = ""
    while removed != tag:
        run = math[-1]
        removed = "".join(run.itertext()) + removed
        if not tag.endswith(removed):
            raise ValueError(f"Unrecognized equation number {tag}")
        math.remove(run)
    while (
        len(math)
        and math[-1].tag == qn("m:r")
        and not "".join(math[-1].itertext()).strip()
    ):
        math.remove(math[-1])
    pf.alignment = Align.LEFT
    pf.tab_stops.add_tab_stop(Cm(7.5), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Cm(14.98), WD_TAB_ALIGNMENT.RIGHT)
    p.clear()
    p.add_run("\t")
    p._p.append(math)
    font(p.add_run("\t" + tag), 12)


def format_tables(doc):
    for table in doc.tables:
        count = len(table.columns)
        size = 10 if count <= 4 else 9 if count <= 7 else 8
        if len(table.rows) > 30:
            size = 9
            for edge in table._tbl.xpath(
                "./w:tblPr/w:tblCellMar/w:top|./w:tblPr/w:tblCellMar/w:bottom"
            ):
                edge.set(qn("w:w"), "12")
        dims = [round(c.width * WIDTH / Cm(16.7)) for c in table.columns]
        for c, width in zip(table.columns, dims):
            c.width = width
        node = table._tbl.getnext()
        note = (
            node is not None
            and node.tag == qn("w:p")
            and Paragraph(node, doc).text.startswith(("注　", "注："))
        )
        for i, row in enumerate(table.rows):
            for j, cell in enumerate(row.cells):
                cell.width = dims[j]
                for p in cell.paragraphs:
                    pf = layout(
                        p,
                        size * 1.35 + 1,
                        align=Align.LEFT
                        if j == 0 or len(p.text) > 12
                        else Align.CENTER,
                    )
                    pf.keep_with_next = i + 1 < len(table.rows) or note
                    pf.keep_together = True
                    for r in p.runs:
                        font(r, size, bold=i == 0)
                    if i == 0:
                        add(
                            add(cell._tc.get_or_add_tcPr(), "tcBorders"),
                            "bottom",
                            val="single",
                            sz=5,
                            color="000000",
                        )
        for sh in table._tbl.xpath(".//w:shd"):
            sh.set(qn("w:fill"), "FFFFFF")
        for edge in table._tbl.xpath(".//w:tblBorders/*"):
            edge.set(qn("w:color"), "000000")


def superscript_citations(doc, refs, appendix):
    in_refs = False
    for p in doc.element.xpath(".//w:body//w:p"):
        if p is refs or p is appendix:
            in_refs = p is refs
        if in_refs:
            continue
        for r in p.xpath("./w:r[w:t]"):
            if len(r.xpath("w:t")) != 1:
                continue
            t = r.xpath("w:t")[0].text or ""
            if not CITATION.search(t) or (
                CITATION.fullmatch(t) and p.xpath("ancestor::w:tc")
            ):
                continue
            for i, chunk in enumerate(CITATION.split(t)):
                if not chunk:
                    continue
                new = deepcopy(r)
                text = new.xpath("w:t")[0]
                text.text = "[" + chunk + "]" if i % 2 else chunk
                text.set(qn("xml:space"), "preserve")
                if i % 2:
                    add(new.get_or_add_rPr(), "vertAlign", val="superscript")
                r.addprevious(new)
            p.remove(r)


def save(doc):
    # Word keeps the SVG master plus a full-resolution PNG compatibility fallback.
    raw = BytesIO()
    doc.save(raw)
    with (
        zipfile.ZipFile(raw) as zin,
        zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as out,
    ):
        xml = etree.fromstring(zin.read("word/document.xml"))
        rels = etree.fromstring(zin.read("word/_rels/document.xml.rels"))
        types = etree.fromstring(zin.read("[Content_Types].xml"))
        etree.SubElement(
            types, types[0].tag, Extension="svg", ContentType="image/svg+xml"
        )
        for n, picture in enumerate(xml.iter(qn("pic:pic"))):
            path = Path(picture.find(".//" + qn("pic:cNvPr")).get("descr", ""))
            if path.parent != Path("../build/docs"):
                continue
            filename = path.stem
            blip = picture.find(".//" + qn("a:blip"))
            relid = f"rIdVector{n}"
            etree.SubElement(
                rels,
                rels[0].tag,
                Id=relid,
                Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
                Target=f"media/{filename}.svg",
            )
            ext = etree.SubElement(
                etree.SubElement(blip, qn("a:extLst")),
                qn("a:ext"),
                uri="{96DAC541-7B7A-43D3-8B79-37D633B846F1}",
            )
            ns = "http://schemas.microsoft.com/office/drawing/2016/SVG/main"
            etree.SubElement(ext, "{" + ns + "}svgBlip", nsmap={"asvg": ns}).set(
                qn("r:embed"), relid
            )
            out.write(
                DOCS / "figures" / (filename + ".svg"),
                "word/media/" + filename + ".svg",
            )
        changes = {
            "word/document.xml": xml,
            "word/_rels/document.xml.rels": rels,
            "[Content_Types].xml": types,
        }
        for name in zin.namelist():
            data = (
                etree.tostring(
                    changes[name],
                    encoding="UTF-8",
                    xml_declaration=True,
                    standalone=True,
                )
                if name in changes
                else zin.read(name)
            )
            out.writestr(name, data)


def main(pages=None):
    if any(
        not (BUILD / (name + ".png")).exists()
        for name in ("ch1_research_map", "ch2_related_work", "ch5_future_work")
    ):
        subprocess.run([sys.executable, str(DOCS / "figures_thesis.py")], check=True)
    s = assemble(pages, plain_toc=True)
    doc = base_document(s)
    for style in ["Normal", "Body Text", "First Paragraph", "Compact", "Block Text"]:
        st = doc.styles[style]
        font(st, 12)
        st.paragraph_format.first_line_indent = Pt(24)
        st.paragraph_format.line_spacing = Pt(20)
        st.paragraph_format.space_before = st.paragraph_format.space_after = Pt(0)
    for name in ["Verbatim Char", "Source Code"]:
        if name in doc.styles:
            font(doc.styles[name], 10)
    for n, size in enumerate([16, 14, 12], 1):
        font(doc.styles["Heading " + str(n)], size, "黑体", True)
    ps = doc.paragraphs

    def locate(label):
        return next(
            i
            for i, p in enumerate(ps)
            if p.text == label and p.style.name == "Heading 1"
        )

    start, toc, body, refs, appendix = map(
        locate, ["摘要", "目录", "第一章　绪论", "参考文献", "附录"]
    )
    sections(doc, ps, start, body)
    headings = [p for p in ps[body:] if p.style.name.startswith("Heading ")]
    if pages is None:
        from build_thesis import existing_pages

        pages = existing_pages([p.text for p in headings])
    toc_entries(ps[toc + 1 : body], headings, pages)
    for i, p in enumerate(ps):
        t = p.text.strip()
        pf = p.paragraph_format
        if i < 17:
            title_page(p, i)
        elif toc < i < body:
            continue
        elif p.style.name.startswith("Heading"):
            level = int(p.style.name[-1])
            if i < body:
                p.style = "Normal"
                for r in p.runs:
                    font(r, 16, "黑体", True)
            if i == toc:
                p.text = "目　录"
                font(p.runs[0], 16, "黑体", True)
            if i < body:
                before, after = (
                    (11, 23)
                    if i == toc
                    else (0, 5)
                    if i == start or t == "Abstract"
                    else (0, 15)
                    if level == 1
                    else (18, 12)
                )
            else:
                before, after = {1: (35, 34), 2: (20, 19), 3: (8, 6)}[level]
            pf = layout(
                p,
                26 if level == 1 else 22,
                align=Align.CENTER if level < 3 else Align.LEFT,
                before=before,
                after=after,
            )
            pf.keep_with_next = pf.keep_together = True
            pf.page_break_before = (
                level == 1 and i not in (start, body)
            ) or t.startswith(("附录 T", "附录 U"))
        elif refs < i < appendix:
            pf = layout(p, 20, -24, Align.JUSTIFY)
            pf.left_indent = Pt(24)
            pf.tab_stops.add_tab_stop(Pt(24))
            pf.keep_together = True
            p.runs[0].text = re.sub(r"^(\[\d+\]) ", r"\1\t", p.runs[0].text)
            for r in p.runs:
                font(r, 12)
        elif p._p.xpath(".//w:drawing"):
            pf = layout(p, align=Align.CENTER, before=5, after=3)
            pf.line_spacing = 1.0
            pf.keep_with_next = True
        elif p._p.xpath(".//m:oMathPara"):
            display_equation(p)
        elif re.match(r"^(附?[图表] [A-Z0-9][-0-9]+(?:\s|$)|本章符号表$)", t) and (
            p.runs and p.runs[0].bold
        ):
            pf = layout(
                p,
                16,
                align=Align.CENTER if len(t) < 44 else Align.JUSTIFY,
                before=5,
                after=4,
            )
            pf.keep_together = True
            pf.keep_with_next = "表" in t[:5]
            for r in p.runs:
                font(r, 10.5)
        elif t.startswith(("注　", "注：")):
            pf = layout(p, 15, before=3, after=4)
            pf.keep_together = True
            for r in p.runs:
                font(r, 10)
        elif t.startswith(("学位论文作者签名", "指导教师签名", "本论文的公开方式")):
            layout(p, 24, before=18)
        elif p.style.name == "Source Code":
            layout(p, 15, align=Align.LEFT)
        else:
            kw = t.startswith(("关键词", "Keywords"))
            pf = layout(
                p,
                20,
                0 if kw or p._p.xpath("w:pPr/w:numPr") else 24,
                Align.JUSTIFY,
                before=0,
            )
            if p._p.xpath(".//m:oMath"):
                pf.line_spacing_rule = 3
            if kw:
                pf.keep_together = True
            for r in p.runs:
                if r.font.size:
                    font(r, 12)
    for sh in doc.inline_shapes:
        ratio = sh.height / sh.width
        sh.width = WIDTH
        sh.height = round(WIDTH * ratio)
    format_tables(doc)
    superscript_citations(doc, ps[refs]._p, ps[appendix]._p)
    for node in doc.element.xpath(".//w:color"):
        node.set(qn("w:val"), "000000")
    if any("$" in (n.text or "") for n in doc.element.xpath(".//w:t")):
        raise ValueError("Unconverted math delimiter in Word text")
    props = doc.core_properties
    props.author = props.last_modified_by = ""
    props.title = TITLE
    props.subject = "中国地质大学（武汉）硕士学位论文"
    save(doc)
    print(
        "Document",
        len(headings),
        "headings,",
        len(doc.tables),
        "tables,",
        len(doc.inline_shapes),
        "figures",
    )


if __name__ == "__main__":
    main()
