# 多 GPU 服务器上交互式地质模型的可见性维护与视图调度研究

中国地质大学（武汉）计算机专业硕士学位论文。

[阅读全文（PDF）](硕士学位论文.pdf) · [可编辑 Word 稿](硕士学位论文.docx) · [Markdown 全文](硕士学位论文.md) · [匿名复算包](匿名复算包.zip)

## 论文与数据

| 内容 | 位置 |
|---|---|
| 三个研究问题与实验证据的对应关系 | [第一章表 1-1](src/01_chapter1.md) |
| 地质剖切、可见性复用、多 GPU 合成与任务调度 | [第二章](src/02_chapter2.md) |
| 局部保持条件、几何筛选、键差分与缓存预选 | [第三章](../ch3/paper/第三章.md)、[附录 A–S](../ch3/paper/第三章配套附录.md) |
| 四卡双覆盖、联合放置、建表时机、准入与迁移 | [第四章](../ch4/paper/第四章.md)、[附录 T](../ch4/paper/第四章配套附录.md) |
| 结果与适用条件 | [第五章](src/05_chapter5.md) |
| 数据来源、本地冻结文件摘要、致谢、成果和人工智能工具使用声明 | [附录 U 与卷尾](src/90_endmatter.md) |

表 3-25 至表 3-28 报告已知视图驻留长度时的预选结果，第 3.6.8 节给出决策组及场景与相机组合两个方向的聚类区间。第四章的表 4-4、4-5、4-14 分别列出热点的静态装表、短回放和稳态实验。表 4-8 和表 4-12 比较 62 人与 86 人配对长测，表 4-10 给出段长变化的结果。附表 T1–T5 列出同步比例扫描、放置对照、单策略长测及安全余量实验。

## 版式

按 [任屹霖](格式参考/面向三维地理信息系统的球体测地线退化八叉树格网研究_任屹霖.pdf)与[陈琨](格式参考/面向三维地质规则块体模型的高效索引与缓存方法研究_陈琨.pdf)的同校论文排版。Word 主稿使用宋体、黑体和 Times New Roman，正文 12 磅、首行缩进 24 磅、行距 20 磅。中文封面和英文扉页各占一页。前置页不印页号，摘要和目录在 PDF 阅读器中使用罗马页签。第一章起从 1 编排，页码置于页眉外侧。作者信息留空期间，偶数页页眉只显示题名。

本机 PDF 从 Noto CJK 和 Liberation 字体副本导出。Word 字体环境或内容变化后，可在 Word 中更新整个目录。分章源稿保留本地书目编号，全文将第三章书目、[第四章书目](../ch4/paper/references.bib)与[补充书目](src/extra_references.md)合并，84 条文献按首次引用编号。

[图 1-1](figures/ch1_research_map.svg)、[图 2-1](figures/ch2_related_work.svg)和[图 5-1](figures/ch5_future_work.svg)为程序绘制的矢量图，Word 同时保留兼容位图。[早期草图与提示词](图占位提示词.md)供查阅生成记录。图 4-3 和图 4-6 由同种子回放重新计算绘制。

封面暂用计算机科学与技术、计算机学院、二〇二七年，学号、姓名、导师及月份留空。英文扉页保留通用硕士学位表述。声明及授权文字为未签署稿，研究成果页列出本研究的程序与数据。学校公开的[格式附件目录](https://graduate.cug.edu.cn/info/1062/5671.htm)列有 2025 年修改正文、2026 年修改附件 1–11 和人工智能工具使用声明。当前导出以两篇同校论文为样式依据，未导入需验证码的附件，尚未进行校内格式和 AIGC 检测。

## 重新生成

从仓库根目录运行以下命令。Python 环境使用 Python 3.12、NumPy、pandas、Matplotlib、python-docx、lxml、PyMuPDF 和 pypandoc，另需 Pandoc、Noto CJK 和 Office 转换器。本机使用 dsoffice。

```bash
python3 -B docs/figures_thesis.py
python3 -B docs/build_pdf.py
python3 -B docs/recompute.py --package
```

[合稿程序](build_thesis.py)读取 [前置部分](src/00_frontmatter.md)、各章及附录。[排版程序](build_docx.py)生成含目录域和可编辑公式的 Word 稿。[导出程序](build_pdf.py)通过[字体副本](build_noto_copy.py)取得分页，回填三个版本的目录，核对书签跳转及插图分辨率。临时文件在仓库的 build/docs 目录中。

解压匿名复算包后，在解压目录运行 `sha256sum -c SHA256SUMS` 和 `python3 docs/recompute.py`。统计复算只需 Python、NumPy 和 pandas。原始 GPU 测量流程见[第三章复现说明](../ch3/docs/复现说明.md)与[第四章实验入口](../ch4/experiments/README.md)。
