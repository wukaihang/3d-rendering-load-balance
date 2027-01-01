#!/usr/bin/env python3
"""Build the editable Word manuscript from docs/硕士学位论文.md.

The chapter-3 typesetter already encodes the repository's preferred fonts,
table rules, captions and equation handling.  This wrapper points that
typesetter at docs/ and adds thesis-level page breaks, header text and core
properties without changing the chapter-3 tooling or any ch4 file.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools/paper"))

import manuscript as m  # noqa: E402
import docx  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align  # noqa: E402
from docx.shared import Pt  # noqa: E402


def main() -> None:
    source = DOCS / "硕士学位论文.md"
    s = source.read_text(encoding="utf-8")
    m.DOC = DOCS
    m.PREFIX["硕士学位论文"] = "硕士学位论文"
    m.make_docx(s, "硕士学位论文", DOCS)

    path = DOCS / "硕士学位论文.docx"
    doc = docx.Document(path)
    section = doc.sections[0]
    section.different_first_page_header_footer = True

    header = section.header.paragraphs[0]
    if header.runs:
        header.runs[0].text = "中国地质大学（武汉）硕士学位论文"
        for run in header.runs[1:]:
            run.text = ""
    else:
        header.add_run("中国地质大学（武汉）硕士学位论文")

    # The generated document inherits the chapter typesetter's body style for
    # the cover.  Centre and size the cover block while leaving the school's
    # actual cover template to be supplied later.
    cover = doc.paragraphs[:13]
    for index, paragraph in enumerate(cover):
        paragraph.alignment = Align.CENTER
        paragraph.paragraph_format.keep_together = True
        for run in paragraph.runs:
            if index == 0:
                run.font.size = Pt(18)
                run.font.bold = True
            elif index == 1:
                run.font.size = Pt(26)
                run.font.bold = True
            elif index == 2:
                run.font.size = Pt(20)
                run.font.bold = True
            elif index == 3:
                run.font.size = Pt(12)
                run.font.italic = True
            elif index == 4:
                run.font.size = Pt(10.5)
            else:
                run.font.size = Pt(12)
    if cover:
        cover[0].paragraph_format.space_before = Pt(72)
        cover[1].paragraph_format.space_before = Pt(6)
        cover[2].paragraph_format.space_before = Pt(42)
        cover[2].paragraph_format.space_after = Pt(8)
        cover[3].paragraph_format.space_after = Pt(10)
    if len(cover) >= 3:
        # Break the long Chinese title at a meaningful boundary instead of
        # letting the renderer split "调度" across two lines.
        title_paragraph = cover[2]
        for run in list(title_paragraph.runs):
            run._element.getparent().remove(run._element)
        first = title_paragraph.add_run("面向交互式地质模型的")
        first.font.size = Pt(20)
        first.font.bold = True
        first.add_break()
        second = title_paragraph.add_run("多 GPU 可见性维护与视图调度研究")
        second.font.size = Pt(20)
        second.font.bold = True

    for paragraph in doc.paragraphs:
        if paragraph.style.name == "Heading 1":
            paragraph.paragraph_format.page_break_before = True

    in_toc = False
    for paragraph in doc.paragraphs:
        if paragraph.style.name == "Heading 1":
            if paragraph.text == "目录":
                in_toc = True
                continue
            if in_toc:
                break
        if in_toc:
            paragraph.paragraph_format.page_break_before = False

    props = doc.core_properties
    props.title = "面向交互式地质模型的多 GPU 可见性维护与视图调度研究"
    props.subject = "中国地质大学（武汉）硕士学位论文（工作稿）"
    props.author = ""
    props.last_modified_by = ""
    props.comments = ""
    doc.save(path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
