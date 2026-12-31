# 面向交互式地层裁剪的多 GPU 增量可见性维护方法

移动裁剪平面或切换地层显隐时，哪些可见性信息能够复用？本仓库面向中国地质大学（武汉）计算机专业硕士学位论文写作，收录第三章论文稿、配套附录、渲染代码、正式测量、对照实验与复算程序，以及第四章多用户调度的研究与实验准备材料。

[学位论文与附录 PDF](paper/release/chapter3-with-appendix.pdf) · [可编辑 Word](paper/release/chapter3.docx) · [结果工作簿](results/results.xlsx) · [复现说明](docs/复现说明.md)

## 第四章　面向多用户地质模型交互渲染的多 GPU 副本放置与帧时约束调度

第四章研究在多用户帧时约束下，如何为一个固定视图保留两张可独立成图的 GPU。按每条片元可能胜出的裁剪范围计算候选表字节，再决定各卡保留的区间。已有 REGIS II 与 GeoMol17 七界面窗口的四卡核验和 24 用户固定会话回放；回放未出现迟到，尚未测到容量边界。动态入场与可持续并发容量待测。

[研究方案](docs/literature/第四章/研究方案.md) · [相关工作](docs/literature/第四章/相关工作.md) · [参考文献](docs/literature/第四章/参考文献.bib) · [实验设计](docs/literature/第四章/实验设计.md) · [四卡实测](docs/literature/第四章/四卡实测.md) · [双历史对照](docs/literature/第四章/历史图块判定.md) · [模型库清单](docs/literature/第四章/模型库/models.csv)

## 第三章主要结果

- **计算与通信。** 五条四卡对照轨迹中，单键联合方法相对全绘制基线 V 节省 10.04%–31.98% 的整段时间。见[第三章表 3-10](paper/第三章.md)及[同轮记录](results/tables/diagnostics/m4_rounds.csv)。
- **重绘范围与裁剪下界。** 固定编号差分传输后，选择性重绘相对输入变化重绘节时 25.68%–41.83%。在八个固定视图中，逐像素链表启用裁剪下界后节时 4.59%–23.26%。G1 低倍率下的有序连续表有一组增时 1.19%。见[第三章表 3-9 和表 3-11](paper/第三章.md)及[实测记录恢复方法](docs/复现说明.md#24-四卡补充实验-s1-与-s2)。
- **跨卡数预选。** 在 E2 上固定规则后，E5 用 72 个条件检验 24 种配置。严格规则命中 34 个整段最优配置，49 个条件的损失不超过 5%，平均损失为 5.930%。72 个条件共用 12 种决策输入。见[分项成绩](results/tables/validation/E5_primary.csv)和[区域差异](results/tables/validation/E5_regions.csv)。
- **慢帧与资源约束。** 同一选择只命中 8 个最长帧最优配置。2 ms 上限且不限制显存时有 7 个条件超限。见[预算明细](results/tables/validation/E5_budget_cases.csv)及[反例](results/tables/validation/E5_exceed_2ms.csv)。这些结果不能保证未知轨迹下的每帧时限。

## 从干净检出开始

Linux 环境需要 Python 3.12、GNU Make、Bash 和支持 C++17 的 g++。核验和复算均使用仓库记录，无需显卡、原始模型和网络服务。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
make check
make reproduce
```

`make check` 核验数据来源、实验输入、算法算例、预测、文稿表格、引文与交付文件。`make reproduce` 包含上述检查，并从原始记录重建全部计时块、设备采样和基线汇总。只读复算使用临时目录。按原始 Git 对象核对 6,053 份记录及 29 份源码包可另执行 `make verify-history`，需要本地保留提交 `a4af400`。

## 目录

| 目录 | 内容 |
|---|---|
| [paper/](paper/) | [学位论文第三章](paper/第三章.md)、[配套附录](paper/第三章配套附录.md)、[参考文献](paper/references.bib)、插图及 [PDF 和 Word](paper/release/) |
| [docs/](docs/) | [表号与批次对照](docs/实验版本清单.md)、[文献调研与创新性评价](docs/literature/调研与创新性评价.md)、[方法证据](docs/literature/证据复核.md)、[实验方案](docs/protocols/) |
| [src/](src/) | [光栅化与合成](src/renderer/)、[可见性维护与配置预选](src/clipping/)、[模型转换](src/datasets/) |
| [data/](data/) | [荷兰模型](data/REGIS/)、[瑞士栅格](data/GeoMol17/)的来源、窗口与校验值。原始大模型按来源获取 |
| [experiments/](experiments/) | 正式实验、基线复测、输入重建与封存校验入口 |
| [results/](results/) | [正式批次](results/validation/)、[论文使用的基线](results/baselines/)、[分析表](results/tables/)和[工作簿](results/results.xlsx) |
| [analysis/](analysis/) | [正式评分](analysis/validation/)、[开发集与诊断](analysis/diagnostics/)、[基线归约](analysis/baselines/) |
| [tests/](tests/) · [tools/](tools/) | CPU 反例、完整性检查、图文排版、交付件核验 |

## 重绘、排版与真机重测

安装 `requirements/publish.txt` 并按[字体与输出说明](docs/复现说明.md)准备字体。`make publish FONTS=/path/to/fonts` 在 `build/` 生成第三章与附录的可编辑文稿、带跳转的 PDF、离线 HTML、17 张图及电子表格。

真机重测从[实验入口](experiments/README.md)开始，使用新的输出目录。正式运行需要四张 GPU 和匹配的模型。实验记录、源码发布包与原包的关系见[溯源说明](results/README.md)。数据署名及授权范围见[复现说明第 6 节](docs/复现说明.md)。

第三章新增的[重绘与裁剪下界补充实验](docs/protocols/第三章补充验证方案.md)独立运行。用 `make check-supplement` 做 CPU 检查，`make supplement-pack` 生成上机包。模型准备、分组试跑、续跑和出表见[四卡上机说明](experiments/四卡上机.md)。
