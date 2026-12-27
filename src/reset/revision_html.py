"""Standalone offline manuscript reader. Uses native browser MathML."""

import base64
import re
import sys
from pathlib import Path

import markdown
from latex2mathml.converter import convert

source = Path("docs/第三章小论文/中文稿.md")
raw = source.read_text()
math = []


def formula(match):
    math.append(convert(match[2], display="block" if len(match[1]) == 2 else "inline"))
    return f"MATHPLACEHOLDER{len(math) - 1}END"


body = markdown.markdown(
    re.sub(r"(\$\$?)(.+?)\1", formula, raw, flags=re.DOTALL),
    extensions=["tables", "fenced_code"],
)
for i, item in enumerate(math):
    body = body.replace(f"MATHPLACEHOLDER{i}END", item)


def embed(match):
    path = source.parent / match[1]
    return (
        'src="data:image/png;base64,'
        + base64.b64encode(path.read_bytes()).decode()
        + '"'
    )


body = re.sub('src="([^"]+)"', embed, body)
body = re.sub(r'<a href="\.\.[^"]+">([^<]+)</a>', r"\1（见随附复现包）", body)
body = body.replace("<table>", '<div class="table"><table>').replace(
    "</table>", "</table></div>"
)
style = """
body{font-family:system-ui,sans-serif;max-width:960px;margin:3rem auto;padding:0 5%;line-height:1.85;color:#18354b}
h1,h2,h3{line-height:1.45;text-wrap:balance}
h2{border-top:1px solid #d5e0e5;padding-top:1em;margin-top:2em}
a,h3{color:#087d77}
pre,code{background:#edf5f5}pre{padding:1em;overflow:auto}
img{display:block;max-width:100%;margin:1em auto;max-height:420px}
.table{overflow:auto}table{border-collapse:collapse;font-size:.93rem;width:100%}
th,td{padding:6px;border-bottom:1px solid #dce5eb}th{background:#edf5f5}
math[display=block]{overflow:auto}
@media print{body{margin:0;font-size:10pt;padding:0}table,img,tr,pre{break-inside:avoid}h2,h3{break-after:avoid}}
"""
Path(sys.argv[1]).write_text(
    f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{raw.splitlines()[0][2:]}</title><style>{style}</style><body>{body}</body></html>'
)
print(
    f"{len(math)} formulas, {body.count('<table>')} tables, {body.count('<img')} figures"
)
