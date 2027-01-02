"""Assemble the manuscript, resolving chapter-local reference IDs in reading order."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = Path(__file__).resolve().parent
SRC = DOCS / "src"

FIGURE_DUPLICATE = "Li2025GeologicalPPLL"


def read(name: str) -> str:
    # Resolve figure links one level higher in the assembled manuscript.
    text = (SRC / name).read_text(encoding="utf-8")
    return text.replace("](../figures/", "](figures/")


def strip_local_links(text: str) -> str:
    """Keep image links and external links; unwrap links to local files."""
    # Keep the match on one line.  A display formula such as
    # ``J_f=[h_f,\beta_f)`` contains an unmatched square bracket; allowing a
    # newline in the label would turn the next image into a "local link" and
    # drop its path.
    pattern = re.compile(r"(?<!!)\[([^\]\n]+)\]\(([^)\n]+)\)")

    def repl(match: re.Match[str]) -> str:
        label, target = match.group(1), match.group(2)
        if target.startswith(("http://", "https://", "#")):
            return match.group(0)
        return label

    return pattern.sub(repl, text)


def chapter3_parts() -> tuple[str, str, list[str]]:
    raw = (ROOT / "ch3/paper/第三章.md").read_text(encoding="utf-8")
    marker = "## 本章参考文献"
    if marker not in raw:
        raise RuntimeError("chapter 3 reference heading not found")
    main, refs = raw.split(marker, 1)
    main = strip_local_links(main).replace("配套附录", "附录")
    refs = [line for line in refs.splitlines() if re.match(r"^\[\d+\] ", line)]
    if len(refs) != 41:
        raise RuntimeError(f"expected 41 chapter-3 references, found {len(refs)}")
    return main.rstrip() + "\n", "", refs


def chapter4_parts() -> str:
    paper = ROOT / "ch4/paper"
    raw = (paper / "第四章.md").read_text(encoding="utf-8")
    for name in re.findall(r"!\[[^\n]*?\]\((figures/[^/\n)]+\.png)\)", raw):
        source, target = paper / name, DOCS / name
        if not target.exists() or source.read_bytes() != target.read_bytes():
            shutil.copyfile(source, target)
    body = strip_local_links(raw)
    return body.rstrip() + "\n"


def appendix_part() -> str:
    raw = (ROOT / "ch3/paper/第三章配套附录.md").read_text(encoding="utf-8")
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "# 第三章配套附录":
        raise RuntimeError("unexpected chapter-3 appendix title")
    body = "\n".join(lines[1:]).lstrip("\n")
    body = strip_local_links(body).replace("配套附录", "附录")
    body = body.replace(
        "表内“本次大修”沿用历史归档批次名称，不包括本次 E1 至 E5。 ",
        "扩展验证批次不含 E1 至 E5。",
    )
    body = body.replace("本次大修", "扩展验证")
    body = re.sub(r"(附录 [A-S])(?=[给列])", r"\1 ", body)
    return (
        "# 附录\n\n"
        "附录 A–S 收录第三章的补充数据、诊断和实现细节，"
        "附录 T 列出第四章的放置与调度补充结果，附录 U 说明数据来源和复算方法。\n\n"
        + body.rstrip()
        + "\n"
    )


def parse_bib(path: Path):
    text = path.read_text(encoding="utf-8")
    entries = []
    for match in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", text, re.DOTALL):
        kind, key, body = match.groups()

        def field(name: str, body=body) -> str:
            found = re.search(
                r"\b" + name + r"\s*=\s*[{\"](.*?)[}\"],?\s*\n", body, re.DOTALL
            )
            return re.sub(r"[{}]", "", found.group(1)).strip() if found else ""

        entries.append(
            {
                "kind": kind,
                "key": key,
                "author": field("author"),
                "title": field("title"),
                "journal": field("journal"),
                "booktitle": field("booktitle"),
                "year": field("year"),
                "volume": field("volume"),
                "number": field("number"),
                "pages": field("pages"),
                "eid": field("eid"),
                "doi": field("doi"),
                "url": field("url"),
                "howpublished": field("howpublished"),
                "eprint": field("eprint"),
            }
        )
    return entries


def format_authors(raw: str) -> str:
    authors = []
    for item in raw.split(" and "):
        if "," in item:
            last, first = item.split(",", 1)
        else:
            last, first = item, ""
        initials = " ".join(word[0] for word in re.findall(r"[A-Za-z]+", first))
        last = last.replace('\\"u', "ü").replace("{", "").replace("}", "")
        authors.append(last + (" " + initials if initials else ""))
    if len(authors) > 3:
        return ", ".join(authors[:3]) + ", et al"
    return ", ".join(authors)


def format_new_reference(number: int, entry: dict[str, str]) -> str:
    title = entry["title"].replace("\\&", "&").replace("--", "–")
    authors = format_authors(entry["author"])
    if entry["kind"] == "article":
        tail = f"{entry['year']}"
        if entry["volume"]:
            tail += f", {entry['volume']}"
            if entry["number"]:
                tail += f"({entry['number']})"
        pages = entry["pages"] or entry["eid"]
        if pages:
            tail += f", {pages.replace('--', '–')}"
        body = f"[{number}] {authors}. {title}[J]. {entry['journal'].replace('\\&', '&').replace('--', '–')}, {tail}."
    elif entry["kind"] == "misc":
        how = entry["howpublished"] or f"arXiv preprint arXiv:{entry['eprint']}"
        body = f"[{number}] {authors}. {title}[R]. {how}, {entry['year']}."
    else:
        tail = entry["year"]
        if entry["pages"]:
            tail += f", {entry['pages'].replace('--', '–')}"
        booktitle = entry["booktitle"].replace("\\&", "&").replace("--", "–")
        body = f"[{number}] {authors}. {title}[C]//{booktitle}. {tail}."
    return body


def chapter4_references() -> list[str]:
    entries = parse_bib(ROOT / "ch4/paper/references.bib")
    if len(entries) != 36:
        raise RuntimeError(
            f"expected 36 chapter-4 bibliography entries, found {len(entries)}"
        )
    refs = []
    number = 42
    for entry in entries:
        if entry["key"] == FIGURE_DUPLICATE:
            continue
        refs.append(format_new_reference(number, entry))
        number += 1
    if number != 77:
        raise RuntimeError(f"expected 35 new references, generated {len(refs)}")
    return refs


CITATION = re.compile(r"(?<!!)\[(\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*)\](?!\()")


def reference_text(line: str) -> str:
    dataset = re.search(r"\((https?://[^)]+)\)\[DS\]", line)
    line = re.sub(
        r"\s+\[(?:出版记录|会议索引|数据文件|GeoTIFF 界面数据示例及版本说明)\].*$",
        "",
        line,
    )
    line = re.sub(r"\[([^]\n]+)\]\(https?://.*?\)(?=\[[A-Z])", r"\1", line)
    line = re.sub(r"^.*?\] ", "", line, count=1)
    line = re.sub(r"(\d{4}, \d+(?:\(\d+\))?), (\d+–\d+|e?\d+)\.", r"\1: \2.", line)
    if dataset:
        line = (
            line.replace("[DS]", "[DS/OL]").replace(" ©swisstopo.", "")
            + " "
            + dataset[1]
            + "."
        )
    return line.replace(" Published online 3 April 2026.", "")


def renumber(sections: list[str], sources: list[str]) -> tuple[list[str], str]:
    bibliography = {int(s[1 : s.index("]")]): reference_text(s) for s in sources}
    order = {}

    def convert(match: re.Match[str]) -> str:
        numbers = []
        for part in match[1].split(","):
            interval = [int(x) for x in part.split("-")]
            for old in range(interval[0], interval[-1] + 1):
                if old not in bibliography:
                    raise ValueError(f"Unknown citation {old}")
                numbers.append(order.setdefault(old, len(order) + 1))
        ranges = []
        for n in sorted(set(numbers)):
            if ranges and ranges[-1][-1] + 1 == n:
                ranges[-1].append(n)
            else:
                ranges.append([n])
        parts = [
            f"{g[0]}-{g[-1]}" if len(g) > 2 else ",".join(map(str, g)) for g in ranges
        ]
        return "[" + ",".join(parts) + "]"

    chapters = [CITATION.sub(convert, s) for s in sections]
    if bibliography.keys() != order.keys():
        raise ValueError(f"Uncited sources: {bibliography.keys() - order.keys()}")
    refs = [f"[{n}] {bibliography[k]}" for k, n in order.items()]
    return chapters, "\n\n".join(["# 参考文献", *refs])


def existing_pages(headings):
    pdf = DOCS / "硕士学位论文.pdf"
    if pdf.exists():
        import pymupdf

        with pymupdf.open(pdf) as doc:
            toc = doc.get_toc()
        if toc and headings == [row[1] for row in toc]:
            return {title: number - toc[0][2] + 1 for _, title, number in toc}
    return {}


def main(pages=None, plain_toc=False) -> str:
    front = read("00_frontmatter.md")
    ch3, _, refs3 = chapter3_parts()
    other = read("extra_references.md").strip().split("\n\n")
    chapters = [
        read("01_chapter1.md"),
        read("02_chapter2.md"),
        ch3,
        chapter4_parts(),
        read("05_chapter5.md"),
        appendix_part(),
        (ROOT / "ch4/paper/第四章配套附录.md").read_text(encoding="utf-8"),
        read("90_endmatter.md"),
    ]
    chapters, refs = renumber(chapters, refs3 + chapter4_references() + other)
    chapters.insert(5, refs)
    body = "\n\n".join(section.strip() for section in chapters)
    body = re.sub(r"(?<!附)(图|表) ([A-U]\d+)", r"附\1 \2", body)
    body = re.sub(r"\n+(?:<!-- PAGEBREAK -->\s*)?\n+(?=# )", "\n\n", body)
    headings = re.findall(r"^#{1,3} (.+)$", body, re.MULTILINE)
    toc = "\n\n".join(headings)
    if pages is None:
        pages = existing_pages(headings)

    def render(entries):
        return front.replace("<!-- TOC -->", entries).strip() + "\n\n" + body + "\n"

    text = render("\n\n".join(f"{h} …… {pages[h]}" for h in headings) if pages else toc)
    out = DOCS / "硕士学位论文.md"
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text)} chars)")
    return render(toc) if plain_toc else text


if __name__ == "__main__":
    main()
