# 面向交互式地质模型的多 GPU 可见性维护与视图调度研究

本仓库收录中国地质大学（武汉）计算机专业硕士学位论文的工作稿、代码和实验记录。第三章研究移动裁剪面或切换地层显隐时如何复用可见性信息，第四章研究多位用户共享 GPU 时如何放置视图状态并安排重建。

- [ch3/](ch3/)：第三章论文稿、配套附录、渲染代码、正式测量、对照实验与复算程序。
- [ch4/](ch4/)：第四章研究文档、论文物料、实验代码、测量记录与核验程序，按 `paper/`、`docs/`、`src/`、`experiments/`、`results/`、`analysis/`、`tests/` 分开放置。
- [tools/](tools/) 提供文稿排版和交付件核验工具。
- [docs/](docs/) 收录第一至五章、参考文献和附录的 [Markdown 全文](docs/硕士学位论文.md)、[Word 工作稿](docs/硕士学位论文.docx)和 [PDF 预览](docs/硕士学位论文.pdf)。第四章已纳入 12 批正式补测，第 4.5.13 节说明适用范围。

## 第三章　面向交互式地层裁剪的多 GPU 增量可见性维护

[学位论文与附录 PDF](ch3/paper/release/chapter3-with-appendix.pdf) · [可编辑 Word](ch3/paper/release/chapter3.docx) · [结果工作簿](ch3/results/results.xlsx) · [复现说明](ch3/docs/复现说明.md) · [章节说明](ch3/README.md)

- **计算与通信。** 五条四卡对照轨迹中，单键联合方法相对全绘制基线 V 节省 10.04%–31.98% 的整段时间。见[第三章表 3-10](ch3/paper/第三章.md)及[同轮记录](ch3/results/tables/diagnostics/m4_rounds.csv)。
- **重绘范围与裁剪下界。** 固定编号差分传输后，选择性重绘相对输入变化重绘节时 25.68%–41.83%。在八个固定视图中，逐像素链表启用裁剪下界后节时 4.59%–23.26%。G1 低倍率下的有序连续表有一组增时 1.19%。见[第三章表 3-9 和表 3-11](ch3/paper/第三章.md)及[实测记录恢复方法](ch3/docs/复现说明.md#24-四卡补充实验-s1-与-s2)。
- **跨卡数预选。** 在 E2 上固定规则后，E5 用 72 个条件检验 24 种配置。严格规则命中 34 个整段最优配置，49 个条件的损失不超过 5%，平均损失为 5.930%。72 个条件共用 12 种决策输入。见[分项成绩](ch3/results/tables/validation/E5_primary.csv)和[区域差异](ch3/results/tables/validation/E5_regions.csv)。
- **慢帧与资源约束。** 同一选择只命中 8 个最长帧最优配置。2 ms 上限且不限制显存时有 7 个条件超限。在 1 ms 硬预算下，REGIS II 中频的 24 项配置只有 3 项四卡配置可行；双卡进入可行集约需 1.032 ms，单卡约需 1.787 ms，因此四卡真正必要的区间在约 1.032 ms 以下。这不支持“60 Hz 必须多卡”的结论。见[预算明细](ch3/results/tables/validation/E5_budget_cases.csv)及[反例](ch3/results/tables/validation/E5_exceed_2ms.csv)。这些结果不能保证未知轨迹下的每帧时限。

## 第四章　面向多用户地质模型交互渲染的视图状态放置与帧时约束调度

第四章研究多用户同时换视图时，如何放置模型副本、分配建表机会并满足每位用户的帧时约束。[第四章工作稿](ch4/paper/第四章.md)给出可胜区间、四卡双覆盖、多用户联合放置、逐周期建表和准入的方法与已完成实验。[多模型负载均衡实测](ch4/docs/多模型负载均衡.md)让 31 个模型的 62 个会话都参与渲染，比较五档同步负载下的单键、候选表和逐周期调度。每个模型在两卡各有一个副本。四卡热点模型另测按裁剪范围分段、双覆盖、逐卡显存配额和到达准入，130 项目录另测固定人数与错峰到达。已知段长为 15 帧、75% 强制同步时，62 人与 86 人长测中逐周期相对仅段首的同种子累计服务时间节时率中位数分别为 16.47% 和 11.94%。86 人长测三种策略均为 60/60 轮逐人达标。

- [研究方案](ch4/docs/研究方案.md) · [相关工作](ch4/docs/相关工作.md) · [实验设计](ch4/docs/实验设计.md) · [四卡实测](ch4/docs/四卡实测.md) · [双历史对照](ch4/docs/历史图块判定.md)
- [第四章正文](ch4/paper/第四章.md) · [参考文献](ch4/paper/references.bib) · [调度决策图](ch4/paper/figures/调度决策.svg) · [模型库清单](ch4/src/model-library/models.csv)
- [同步比例与滚动建表](ch4/paper/figures/同步比例与滚动建表.svg) · [全同步建表时序](ch4/paper/figures/全同步建表时序.svg) · [建表时机配对复测](ch4/paper/figures/建表时机配对复测.svg) · [62 会话长测记录](ch4/results/model-library-31/confirm75/)
- [高同步调度消融](ch4/paper/figures/逐周期调度消融.svg) · [240 轮原始记录](ch4/results/model-library-31/ablation/) · [联合放置明细](ch4/results/verification/joint.csv) · [热点模型四卡回放](ch4/results/verification/joint-replay/)
- [成批准入与老用户记录](ch4/results/verification/pool-replay/) · [持续到达与表池准入](ch4/paper/figures/持续到达与表池准入.svg) · [同名单复测记录](ch4/results/verification/stream-replay/)
- [补充实验结果](ch4/docs/补充实验.md) · [三策略长测](ch4/results/model-library-31/feedback75/) · [86 人独立确认](ch4/results/supplement/capacity/) · [余量与反馈交叉长测](ch4/results/supplement/margin-long/)
- [实验入口](ch4/experiments/README.md) · [结果说明](ch4/results/README.md)
- [章节说明](ch4/README.md)

## 从干净检出开始

Linux 环境需要 Python 3.12、GNU Make、Bash 和支持 C++17 的 g++。第三章的核验和复算使用仓库记录，无需显卡、原始模型和网络服务。第四章的 CPU 核验同样不依赖显卡。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r ch3/requirements.txt
make -C ch3 check
make -C ch3 reproduce
make -C ch4 check
```

`make -C ch3 check` 核验数据来源、实验输入、算法算例、预测、文稿表格、引文与交付文件。`make -C ch3 reproduce` 包含上述检查，并从原始记录重建全部计时块、设备采样和基线汇总。只读复算使用临时目录。按原始 Git 对象核对 6,053 份记录及 29 份源码包可另执行 `make -C ch3 verify-history`，需要本地保留提交 `a4af400`。

## 目录

| 目录 | 内容 |
|---|---|
| [ch3/](ch3/) | 第三章全部材料，详见[章节说明](ch3/README.md) |
| [ch3/paper/](ch3/paper/) | [学位论文第三章](ch3/paper/第三章.md)、[配套附录](ch3/paper/第三章配套附录.md)、[参考文献](ch3/paper/references.bib)、插图及 [PDF 和 Word](ch3/paper/release/) |
| [ch3/docs/](ch3/docs/) | [表号与批次对照](ch3/docs/实验版本清单.md)、[文献调研与创新性评价](ch3/docs/literature/调研与创新性评价.md)、[方法证据](ch3/docs/literature/证据复核.md)、[实验方案](ch3/docs/protocols/) |
| [ch3/src/](ch3/src/) | [光栅化与合成](ch3/src/renderer/)、[可见性维护与配置预选](ch3/src/clipping/)、[模型转换](ch3/src/datasets/) |
| [ch3/data/](ch3/data/) | [荷兰模型](ch3/data/REGIS/)、[瑞士栅格](ch3/data/GeoMol17/)的来源、窗口与校验值。原始大模型按来源获取 |
| [ch3/experiments/](ch3/experiments/) | 正式实验、基线复测、输入重建与封存校验入口 |
| [ch3/results/](ch3/results/) | [正式批次](ch3/results/validation/)、[论文使用的基线](ch3/results/baselines/)、[分析表](ch3/results/tables/)和[工作簿](ch3/results/results.xlsx) |
| [ch3/analysis/](ch3/analysis/) | [正式评分](ch3/analysis/validation/)、[开发集与诊断](ch3/analysis/diagnostics/)、[基线归约](ch3/analysis/baselines/) |
| [ch3/tests/](ch3/tests/) · [tools/](tools/) | CPU 反例、完整性检查、图文排版、交付件核验 |
| [ch4/](ch4/) | 第四章全部材料，详见[章节说明](ch4/README.md) |
| [ch4/paper/](ch4/paper/) | 第四章[正文](ch4/paper/第四章.md)、[参考文献](ch4/paper/references.bib)与[插图](ch4/paper/figures/) |
| [ch4/docs/](ch4/docs/) | 第四章研究方案、相关工作、实验设计及实测文档 |
| [ch4/src/](ch4/src/) | 第四章[模型库](ch4/src/model-library/)、[31 模型调度](ch4/src/model-library-31/)、[四卡核验](ch4/src/verification/)源码 |
| [ch4/experiments/](ch4/experiments/) | 第四章重测与复算入口，见[实验入口](ch4/experiments/README.md) |
| [ch4/results/](ch4/results/) | 第四章[31 模型记录](ch4/results/model-library-31/)、[四卡记录](ch4/results/verification/)和[补充实验记录](ch4/results/supplement/)，见[结果说明](ch4/results/README.md) |
| [ch4/analysis/](ch4/analysis/) · [ch4/tests/](ch4/tests/) | 第四章统计复算、绘图与 CPU 核验 |
| [docs/](docs/) | 硕士学位论文工作稿、第三章合入的附录、统一参考文献、插图与排版源文件，见[论文说明](docs/README.md) |

## 重绘、排版与真机重测

安装 `ch3/requirements/publish.txt` 并按[字体与输出说明](ch3/docs/复现说明.md)准备字体。`make -C ch3 publish FONTS=/path/to/fonts` 在 `ch3/build/` 生成第三章与附录的可编辑文稿、带跳转的 PDF、离线 HTML、17 张图及电子表格。

真机重测从[实验入口](ch3/experiments/README.md)开始，使用新的输出目录。正式运行需要四张 GPU 和匹配的模型。实验记录、源码发布包与原包的关系见[溯源说明](ch3/results/README.md)。数据署名及授权范围见[复现说明第 6 节](ch3/docs/复现说明.md)。

第三章新增的[重绘与裁剪下界补充实验](ch3/docs/protocols/第三章补充验证方案.md)独立运行。用 `make -C ch3 check-supplement` 做 CPU 检查，`make -C ch3 supplement-pack` 生成上机包。模型准备、分组试跑、续跑和出表见[四卡上机说明](ch3/experiments/四卡上机.md)。
