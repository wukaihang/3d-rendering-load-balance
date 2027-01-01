#!/usr/bin/env python3
"""Assemble the full master's-thesis Markdown from chapter sources.

Chapter 3, its companion appendix and Chapter 4 are read from the existing
chapter paper directories.  They are copied into the thesis text with local
repository links removed; those files are not modified.  References 42--76 are
generated from the Chapter 4 bibliography, with its duplicate of Chapter 3's
Li et al. entry removed.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = Path(__file__).resolve().parent
SRC = DOCS / "src"

FIGURE_DUPLICATE = "Li2025GeologicalPPLL"


def read(name: str) -> str:
    return (SRC / name).read_text(encoding="utf-8")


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
    raw = (ROOT / "ch4/paper/第四章.md").read_text(encoding="utf-8")
    body = strip_local_links(raw)
    return body.rstrip() + "\n"


def appendix_part() -> str:
    raw = (ROOT / "ch3/paper/第三章配套附录.md").read_text(encoding="utf-8")
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "# 第三章配套附录":
        raise RuntimeError("unexpected chapter-3 appendix title")
    body = "\n".join(lines[1:]).lstrip("\n")
    body = strip_local_links(body).replace("配套附录", "附录")
    return (
        "# 附录\n\n"
        "> 本附录收录第三章的补充数据、诊断、实现细节与复现说明；"
        "正文中的“附录 A–S”均指本附录的相应小节。\n\n"
        + body.rstrip()
        + "\n"
    )


def parse_bib(path: Path):
    text = path.read_text(encoding="utf-8")
    entries = []
    for match in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", text, re.S):
        kind, key, body = match.groups()

        def field(name: str) -> str:
            found = re.search(r"\b" + name + r"\s*=\s*[{\"](.*?)[}\"],?\s*\n", body, re.S)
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
    if entry["doi"]:
        title = f"[{title}](https://doi.org/{entry['doi']})"
    elif entry["url"]:
        title = f"[{title}]({entry['url']})"
    elif entry["eprint"]:
        title = f"[{title}](https://arxiv.org/abs/{entry['eprint']})"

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
        raise RuntimeError(f"expected 36 chapter-4 bibliography entries, found {len(entries)}")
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


def figure_prompt_index() -> str:
    result = ["# 图占位与生图提示词", ""]
    result.append(
        "以下提示词对应正文中尚未生成的示意图。生成后请按对应编号替换正文中的"
        "“图 X-X（待生成）”占位块，并在图下补写正式图题；第 3 章的 8 幅正文图和"
        "附录的 9 幅图以及第 4 章的 6 幅图已有实际图片，不在此列。"
    )
    result.append("")
    pattern = re.compile(
        r"> \*\*(图 \d+-\d+)（待生成）\*\* (.+?)\n>\n> \*\*生图提示词：\*\* (.+?)(?=\n\n|\Z)",
        re.S,
    )
    for part in [
        "docs/src/01_chapter1.md",
        "docs/src/02_chapter2.md",
        "docs/src/05_chapter5.md",
    ]:
        text = (ROOT / part).read_text(encoding="utf-8")
        for match in pattern.finditer(text):
            label, title, prompt = match.groups()
            result.append(f"## {label}　{title.strip()}")
            result.append("")
            result.append(prompt.strip())
            result.append("")
    return "\n".join(result).rstrip() + "\n"


def main() -> None:
    front = read("00_frontmatter.md").rstrip()
    ch1 = read("01_chapter1.md").rstrip()
    ch2 = read("02_chapter2.md").rstrip()
    ch4 = chapter4_parts().rstrip()
    ch5 = read("05_chapter5.md").rstrip()
    endmatter = read("90_endmatter.md").rstrip()
    ch3, _, refs3 = chapter3_parts()
    appendix = appendix_part()
    refs4 = chapter4_references()
    if len(refs4) != 35:
        raise RuntimeError("unexpected chapter-4 reference count")

    references = ["# 参考文献", *refs3, *refs4]
    sections = [
        front,
        ch1,
        ch2,
        ch3,
        ch4,
        ch5,
        "\n\n".join(references).rstrip(),
        appendix.rstrip(),
        endmatter,
    ]
    text = "\n\n".join(sections).rstrip() + "\n"
    out = DOCS / "硕士学位论文.md"
    out.write_text(text, encoding="utf-8")
    (DOCS / "图占位提示词.md").write_text(figure_prompt_index(), encoding="utf-8")
    print(f"wrote {out} ({len(text)} chars)")
    print(f"wrote {DOCS / '图占位提示词.md'}")


if __name__ == "__main__":
    main()
