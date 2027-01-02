"""Paginate the thesis, update the Word TOC and export the linked PDF."""

import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import build_docx as word
import build_noto_copy as preview
import pymupdf
from build_thesis import DOCS, existing_pages

PDF = word.OUTPUT.with_suffix(".pdf")
MD = PDF.with_suffix(".md")


def convert(target):
    preview.main()
    cli = shutil.which("dsoffice")
    if cli:
        command = [cli]
    else:
        command = [
            "/opt/dsh-node/bin/node",
            "/opt/dsh/lib/node_modules/@deepseek-ai/dsh/node_modules/.bin/dsoffice",
        ]
    if Path(command[-1]).is_file():
        subprocess.run(
            [
                *command,
                "convert",
                "--input",
                str(preview.TARGET),
                "--output",
                str(target),
                "--max-image-resolution",
                "1200",
            ],
            check=True,
        )
    else:
        profile = (target.parent / "office").as_uri()
        subprocess.run(
            [
                "libreoffice",
                "-env:UserInstallation=" + profile,
                "--headless",
                "--convert-to",
                'pdf:writer_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},"ReduceImageResolution":{"type":"boolean","value":"false"}}',
                "--outdir",
                str(target.parent),
                str(preview.TARGET),
            ],
            check=True,
        )
        (target.parent / preview.TARGET.with_suffix(".pdf").name).replace(target)


def connect(doc):
    outline = doc.get_toc(False)
    start = outline[0][2] - 1
    entries = []
    for i in range(5, start):
        page = doc[i]
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                title = "".join(span["text"] for span in line["spans"])
                if "....." in title:
                    entries.append((i, line["bbox"], title))
    if len(entries) != len(outline):
        raise ValueError(f"{len(entries)} TOC lines for {len(outline)} headings")
    for (i, bbox, title), (_, name, number, dest) in zip(entries, outline):
        actual, printed = re.split(r"\.{5,}", title)
        if int(printed) != number - start or "".join(actual.split()) != "".join(
            name.split()
        ):
            raise ValueError((title, name, number - start))
        p = doc[i]
        if not any(
            pymupdf.Rect(bbox).intersects(a["from"]) and a.get("page") == number - 1
            for a in p.get_links()
        ):
            p.insert_link(
                {
                    "kind": pymupdf.LINK_GOTO,
                    "from": pymupdf.Rect(bbox),
                    "page": number - 1,
                    "to": pymupdf.Point(0, max(0, dest["to"].y - 32)),
                }
            )
    doc.set_page_labels(
        [
            {"startpage": 0, "style": "", "prefix": ""},
            {"startpage": 3, "style": "R", "firstpagenum": 1},
            {"startpage": start, "style": "D", "firstpagenum": 1},
        ]
    )
    print(
        "Linked",
        len(entries),
        "TOC entries. Arabic page 1 starts on PDF page",
        start + 1,
    )


def check_images(doc):
    # Re-embed the original PNGs if an Office backend reduced their resolution.
    paths = re.findall(r"!\[.*?\]\((figures/.*?\.png)\)", MD.read_text())
    images = [
        (p.number, info)
        for p in doc
        for info in p.get_image_info()
        if info["width"] > 100
    ]
    for (number, info), name in zip(images, paths, strict=True):
        pix = pymupdf.Pixmap(DOCS / name)
        if abs(pix.width / pix.height - info["width"] / info["height"]) > 0.025:
            raise ValueError(f"Unexpected image order near {name}")
        if (pix.width, pix.height) != (info["width"], info["height"]):
            (xref,) = [
                a["xref"]
                for a in doc[number].get_image_info(xrefs=True)
                if a["bbox"] == info["bbox"]
            ]
            doc[number].replace_image(xref, filename=str(DOCS / name))
        if (
            min(
                pix.width / pymupdf.Rect(info["bbox"]).width,
                pix.height / pymupdf.Rect(info["bbox"]).height,
            )
            * 72
            < 300
        ):
            raise ValueError(f"Low resolution for {name}")


def main():
    pages = None
    with TemporaryDirectory(dir=DOCS) as tmp:
        for i in range(4):
            word.main(pages)
            headings = re.findall(
                r"^#{1,3} (.+)$",
                "# 第一章" + MD.read_text().split("# 第一章", 1)[1],
                re.MULTILINE,
            )
            if pages is None:
                pages = existing_pages(headings)
            source = Path(tmp) / f"pass{i}.pdf"
            convert(source)
            with pymupdf.open(source) as doc:
                toc = doc.get_toc()
                if [row[1] for row in toc] != headings:
                    raise ValueError("PDF outline differs from source headings")
                updated = {title: num - toc[0][2] + 1 for _, title, num in toc}
                if updated != pages:
                    print("Rebuilding with actual page numbers", len(doc))
                    pages = updated
                    continue
                connect(doc)
                check_images(doc)
                doc.set_metadata(
                    {"title": word.TITLE, "author": "", "subject": "硕士学位论文"}
                )
                output = Path(tmp) / PDF.name
                doc.save(output, garbage=2, deflate=True)
                output.replace(PDF)
                print("Saved", len(doc), "pages to", PDF)
                return
    raise RuntimeError("Pagination did not converge")


if __name__ == "__main__":
    main()
