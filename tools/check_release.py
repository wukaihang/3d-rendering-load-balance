"""Inspect PDF navigation, editable tables, plots and cached spreadsheet results."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import docx
import openpyxl
import pymupdf as pdf

ROOT = Path(__file__).resolve().parents[1]
EDITIONS = {
    "chapter3": (28, 8),
    "appendix": (57, 9),
    "innovation": (13, 0),
}


def document(file, tables, figures):
    with ZipFile(file) as z:
        assert z.testzip() is None
        for path in z.namelist():
            if path.endswith(".xml"):
                ElementTree.fromstring(z.read(path))
    doc = docx.Document(file)
    assert len(doc.tables) == tables and len(doc.inline_shapes) == figures, file
    math = len(doc.element.xpath(".//m:oMath"))
    print(file.name, tables, "tables,", figures, "figures,", math, "equations")


def publication(file):
    with pdf.open(file) as book:
        text = ""
        for page in book:
            content = page.get_text()
            assert len(content) > 90 and "\ufffd" not in content, (file, page.number)
            assert all(
                item not in content
                for item in ("{{", "<!--", "/root/", "/tmp/", "第三章小论文/")
            )
            assert all(
                25 < b[0] and b[2] < page.rect.width - 22
                for b in page.get_text("blocks")
            ), (file, page.number)
            text += content
        internal = [
            link
            for pg in book
            for link in pg.get_links()
            if link["kind"] == pdf.LINK_GOTO
        ]
        assert all(0 <= link["page"] < len(book) for link in internal)
        if file.stem != "innovation":
            assert len(book.get_toc()) >= 30 and len(internal) > 60, file
            for key in (
                "14.76",
                "39.13",
                "3.017",
                "0.083",
                "228",
                "5.93",
                "10,114,560",
            ):
                assert key in text, (file, key)
        if file.stem == "chapter3-with-appendix":
            for key in (
                "图 3-8",
                "表 3-9　固定视图",
                "表 3-11　四卡条件",
                "表 3-28",
                "3.5.4",
                "3.6.2",
                "3.6.3",
                "3.7　本章小结",
                "表 E3",
                "图 O3",
                "表 Q7",
                "表 Q9",
            ):
                assert key in text, key
        print(file.name, len(book), "pages,", len(internal), "internal links")


def workbook(file):
    wb = openpyxl.load_workbook(file, data_only=True)
    formulas = openpyxl.load_workbook(file)
    assert len(wb.sheetnames) == 15
    for i, sheet in enumerate(wb):
        assert not any(c.data_type == "e" for row in sheet for c in row), sheet.title
        if i:
            assert sheet.auto_filter.ref and sheet.freeze_panes
            assert sheet["A3"].hyperlink.location == "'导读'!A1"
            assert (
                wb["导读"].cell(row=14 + i, column=1).hyperlink.location
                == f"'{sheet.title}'!A1"
            )
    for key, size in {
        "留出72": 72,
        "预算28": 28,
        "超限7": 7,
        "预算明细": 2016,
        "配置1728": 1728,
        "控制90": 90,
        "下界216": 216,
        "旧相机32": 32,
        "等大小配对": 108,
        "模型字节数": 216,
    }.items():
        assert wb[key].max_row == size + 4, key
    with (ROOT / "ch3/results/tables/validation/E5_primary.csv").open() as f:
        assert (
            sum(row["metric"] == "total" for row in csv.DictReader(f))
            == wb["留出72"].max_row - 4
        )
    for name, val in (
        ("B9", 72),
        ("C9", 34),
        ("D9", 40),
        ("E9", 49),
        ("F9", 0.05930229917894),
        ("G9", 0.3913164791342),
    ):
        assert abs(wb["导读"][name].value - val) < 1e-10
    for row in list(wb["留出72"].values)[4:]:
        assert abs(row[7] / row[8] - 1 - row[10]) < 1e-9
    assert sum(r[7] for r in list(wb["超限7"].values)[4:]) == 251
    assert sum(c.data_type == "f" for sh in formulas for row in sh for c in row) == 671
    assert Counter(
        r[7]
        for r in list(wb["预算明细"].values)[4:]
        if r[4] == "全程 2 ms" and r[5] == "不限"
    ) == {"超限": 7, "合格": 65}
    print("Excel verified, 15 sheets and 671 formulas")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Disable Python optimization for checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    folder = parser.parse_args().root
    dest = folder / "ch3/paper/release"
    for stem, counts in EDITIONS.items():
        document(dest / f"{stem}.docx", *counts)
    for name in ("chapter3-with-appendix", "innovation"):
        publication(dest / f"{name}.pdf")
    workbook(folder / "ch3/results/results.xlsx")
