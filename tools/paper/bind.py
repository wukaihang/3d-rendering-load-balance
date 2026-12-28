"""Bind existing typeset PDF pairs with internal references, using PyMuPDF."""

from pathlib import Path
import argparse, re
from collections import Counter
import pymupdf as pdf

PAIRS = [
    ("第三章", "第三章配套附录", "第三章含附录"),
    ("中文稿", "补充材料", "中文稿含补充材料"),
    ("英文稿", "英文复核指南", "English-paper-and-guide"),
]
CN = r"(?:图|表) (?:3-\d+|[A-S]\d*|\d+)(?![\d-])"
EN = r"(?:Figure|Table) [0-9]+(?![0-9])"
SEC = r"(?:第 \d+(?:\.\d+){0,2} 节|Section \d+(?:\.\d+){0,2})"
APP = r"(?:配套附录|补充材料|附录) [A-S](?!\d)"
CITE = r"\[(?:[1-9]\d?)(?:,[1-9]\d?)*\]"
target = re.compile(
    r"^(?:(?P<zh>" + CN + r")　|(?P<en>" + EN + r")\.|(?P<cite>\[\d+\]) )"
)
jump = re.compile(
    "|".join(
        "(?P<" + name + ">" + p + ")"
        for name, p in [
            ("item", CN + "|" + EN),
            ("app", APP),
            ("sec", SEC),
            ("cite", CITE),
        ]
    )
)


def lines(page):
    for block in page.get_text(
        "rawdict", flags=pdf.TEXTFLAGS_RAWDICT & ~pdf.TEXT_PRESERVE_IMAGES
    )["blocks"]:
        for line in block.get("lines", ()):
            glyphs = [c for s in line["spans"] for c in s["chars"]]
            txt = "".join(c["c"] for c in glyphs)
            if txt:
                yield txt, glyphs


def bind(src, out, first, second, name):
    both = pdf.open()
    toc = []
    uri = Counter()
    targetpos = {}
    english = first == "英文稿"
    labels = []
    for stem in (first, second):
        with pdf.open(src / (stem + ".pdf")) as d:
            base = len(both)
            labels.append(
                dict(
                    startpage=base,
                    prefix="" if base == 0 else ("Guide-" if english else "S-"),
                    style="D",
                    firstpagenum=1,
                )
            )
            for level, label, pg, details in d.get_toc(simple=False):
                pg += base
                dd = dict(
                    kind=pdf.LINK_GOTO,
                    page=pg - 1,
                    to=details.get("to", pdf.Point(55, 45)),
                    zoom=0.0,
                )
                toc.append([level, label, pg, dd])
                if stem == first:
                    prefix = re.match(r"^(\d+(?:\.\d+){0,2})[ 　]", label)
                    if prefix:
                        targetpos[prefix[1]] = (pg - 1, dd["to"])
                    if label in ("本章参考文献", "参考文献", "References"):
                        refpage = pg - 1
                elif not english:
                    prefix = re.match(r"^(?:附录 )?([A-S])　", label)
                    if prefix:
                        targetpos["A:" + prefix[1]] = (pg - 1, dd["to"])
            if not base:
                meta = d.metadata
                meta["title"] += " with reproduction guide" if english else "（含附录）"
                main = len(d)
            both.insert_pdf(d)
            uri.update(x["uri"] for pg in d for x in pg.get_links() if "uri" in x)
    both.set_metadata(meta)
    both.set_page_labels(labels)
    both.set_toc(toc, collapse=2)
    for i, pg in enumerate(both):
        for line, glyphs in lines(pg):
            hit = target.match(line)
            if not hit:
                continue
            if hit["cite"] and not (refpage <= i < main):
                continue
            key = hit["zh"] or hit["en"] or hit["cite"]
            if key in targetpos:
                raise ValueError((key, i))
            y0 = glyphs[0]["bbox"][1]
            y = max(23, y0 - (272 if key.startswith(("Figure", "图")) else 16))
            targetpos[key] = (i, pdf.Point(50, y))
    assert len(
        {k for k in targetpos if k.startswith(("表", "图", "Figure", "Table"))}
    ) == (22 if english else 97)
    assert all(f"[{i}]" in targetpos for i in range(1, 42))
    if not english:
        assert len({k for k in targetpos if k.startswith("A:")}) == 19
    totals = Counter()

    def insert(page, category, glyphs, key):
        if key not in targetpos or not glyphs:
            return
        i, point = targetpos[key]
        rect = pdf.Rect(glyphs[0]["bbox"])
        for c in glyphs[1:]:
            rect |= pdf.Rect(c["bbox"])
        if rect.is_empty:
            return
        page.insert_link(dict(kind=pdf.LINK_GOTO, page=i, to=point, **{"from": rect}))
        totals[category] += 1

    for i, pg in enumerate(both):
        if refpage <= i < main:
            continue
        for line, glyphs in lines(pg):
            anchor = target.match(line)
            for hit in jump.finditer(line):
                key = hit[0]
                cat = hit.lastgroup
                if hit.start() == 0 and anchor and cat == "item":
                    continue
                if cat == "cite":
                    for digit in re.finditer(r"\d+", key):
                        a = hit.start() + digit.start()
                        b = hit.start() + digit.end()
                        insert(pg, cat, glyphs[a:b], "[" + digit[0] + "]")
                    continue
                if cat == "app":
                    if hit.start() == 0 and line.startswith("附录 "):
                        continue
                    key = "A:" + key[-1]
                if cat == "sec":
                    key = key.split()[1]
                insert(pg, cat, glyphs[hit.start() : hit.end()], key)
    output = out / (name + ".pdf")
    both.save(output, garbage=3, deflate=True)
    both.close()
    with pdf.open(output) as d:
        assert len(toc) == len(d.get_toc())
        links = [it for pg in d for it in pg.get_links()]
        internal = [x for x in links if x["kind"] == pdf.LINK_GOTO]
        assert len(internal) == sum(totals.values())
        assert all(0 <= x["page"] < len(d) and not x["from"].is_empty for x in internal)
        assert Counter(x["uri"] for x in links if "uri" in x) == uri
        for row, ex in zip(toc, d.get_toc(simple=False), strict=True):
            assert row[:3] == ex[:3]
            assert abs(row[3]["to"].y - ex[3]["to"].y) < 1
        print(
            name,
            len(d),
            "pages",
            len(toc),
            "bookmarks",
            dict(totals),
            len(internal),
            "links",
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    args = ap.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    for pair in PAIRS:
        bind(args.source, args.destination, *pair)
