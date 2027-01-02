"""Create a Noto-CJK copy of the Word manuscript for local PDF preview.

The main Word manuscript keeps the conventional 宋体/黑体 names that a later
Word installation can use.  The Linux preview converter here has no such
fonts, so this script maps every explicit text font to Noto Serif/Sans CJK SC
(and DejaVu Sans Mono for code) before the PDF preview is produced.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from lxml import etree

DOCS = Path(__file__).resolve().parent
SOURCE = DOCS / "硕士学位论文.docx"
TARGET = DOCS.parent / "build" / "docs" / "硕士学位论文_noto.docx"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = {"w": W}


def map_fonts(values: list[str]) -> tuple[str, str]:
    text = " ".join(v for v in values if v)
    if any(token in text for token in ("Consolas", "Courier", "DejaVu Sans Mono")):
        return "DejaVu Sans Mono", "Noto Sans CJK SC"
    if any(token in text for token in ("Arial", "黑体", "等线", "Noto Sans")):
        return "Liberation Sans", "Noto Sans CJK SC"
    return "Liberation Serif", "Noto Serif CJK SC"


def patch(xml: bytes) -> bytes:
    root = etree.fromstring(xml)
    for item in root.xpath(".//w:rFonts", namespaces=NS):
        attrs = {etree.QName(k).localname: v for k, v in item.attrib.items()}
        latin, east = map_fonts(
            [attrs.get(k, "") for k in ("ascii", "hAnsi", "eastAsia", "cs")]
        )
        for key in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            item.attrib.pop(f"{{{W}}}{key}", None)
        for key, value in {
            "ascii": latin,
            "hAnsi": latin,
            "cs": latin,
            "eastAsia": east,
        }.items():
            item.attrib[f"{{{W}}}{key}"] = value
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with (
        zipfile.ZipFile(SOURCE) as zin,
        zipfile.ZipFile(TARGET, "w", zipfile.ZIP_DEFLATED) as zout,
    ):
        for info in zin.infolist():
            data = zin.read(info.filename)
            if (
                info.filename.startswith("word/")
                and info.filename.endswith(".xml")
                and b"rFonts" in data
            ):
                data = patch(data)
            zout.writestr(info, data)
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
