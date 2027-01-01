# 第三章　面向交互式地层裁剪的多 GPU 增量可见性维护方法

本章考察固定视点下移动裁剪平面、整层显隐时，需要保留哪些状态，才能持续得到与完整绘制一致的最近可见片元。选用不同缓存和 GPU 数量时，起始帧、视图内更新和设备存储的代价会一起改变。

本目录收录第三章论文稿、配套附录、插图、参考文献、渲染代码、正式测量、对照实验与复算程序。

## 入口

| 用途 | 入口 | 阅读提示 |
|---|---|---|
| 学位论文 | [完整 PDF](paper/release/chapter3-with-appendix.pdf)、[第三章](paper/第三章.md)、[配套附录](paper/第三章配套附录.md)、[可编辑 Word](paper/release/chapter3.docx) | 第 3.1–3.7 节，8 幅图、28 张编号表和 1 张符号表，配套附录 A–S |
| 章节说明 | [论文稿说明](paper/README.md)、[复现说明](docs/复现说明.md) | 论文稿维护与完整复算流程 |
| 文献与创新 | [调研及评价](docs/literature/调研与创新性评价.md)、[证据复核](docs/literature/证据复核.md)、[完整文献库](paper/references.bib)、[文献编号对照](docs/literature/文献编号对照.csv) | 完整库含 [1]–[41] |
| 预算比较 | [帧时与显存约束下的配置对照](docs/预算对照.html) | 对应表 3-20。在本地浏览器打开，可切换 17 条输入 |
| 正式验证 | [复算与数据字典](docs/正式验证.md)、[选择与预算明细](results/tables/validation/E5_budget_cases.csv) | [结果工作簿](results/results.xlsx)覆盖表 3-25–3-28、附录 O5–O8 和 Q5–Q7 |
| 四卡补充实验 | [测量方案](docs/protocols/第三章补充验证方案.md)、[归档与复算](docs/复现说明.md#24-四卡补充实验-s1-与-s2) | 表 3-9 和附录 Q8、Q9；表 3-11 和附录 E3 |
| 数据溯源 | [当前表号与实验版本](docs/实验版本清单.md)、[对照数据字典](docs/对照实验.md)、[复现说明](docs/复现说明.md) | 按正文表号查批次与原始记录 |
| 基线验证设计 | [四方法](docs/protocols/留出验证方案.md)、[在线选择](docs/protocols/在线验证方案.md)、[六方法](docs/protocols/高度界验证方案.md) | 保留原先规定的建模、预测和验证方式 |

## 目录

| 目录 | 内容 |
|---|---|
| [paper/](paper/) | 论文稿、配套附录、插图、参考文献与 PDF/Word 发布件 |
| [docs/](docs/) | 版本清单、正式验证、对照实验、复现说明、协议与文献材料 |
| [src/](src/) | 光栅化与合成、可见性维护与配置预选、模型转换 |
| [data/](data/) | 荷兰与瑞士模型的来源、窗口、层表及校验值 |
| [experiments/](experiments/) | 正式实验、补充实验与基线复测入口，见[实验说明](experiments/README.md) |
| [results/](results/) | 正式批次、基线记录、分析表与结果工作簿，见[结果说明](results/README.md) |
| [analysis/](analysis/) | 正式评分、开发集与诊断分析、基线归约 |
| [tests/](tests/) | CPU 反例、完整性检查与文稿链接核验 |

## 复算与维护

在本目录执行：

```bash
python3 -m pip install -r requirements.txt
make check
make reproduce
```

文稿排版从仓库根目录执行 `make -C ch3 publish FONTS=/path/to/fonts`，排版工具位于仓库级 [tools/](../tools/)。单独复核第四章时执行 `make -C ../ch4 check`。本目录的相对路径以当前目录为起点。
