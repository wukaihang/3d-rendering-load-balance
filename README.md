# 四卡地质模型交互渲染研究 V3

2026 年 12 月 22 日　计算机专业硕士学位论文实验工作区

研究场景为地层面和断层面的显隐、恢复与往返剖切。选择不透明表面作为主线，保持颜色、深度和图元编号逐像素一致。第三章研究布局切换对整段交互的影响，第四章推导旧图块可无损复用的条件，联合实验考察布局与回传开销的相互作用。

## 当前资料

| 需要解决的问题 | 当前入口 |
|---|---|
| 哪两项结论最值得答辩，另外两项如何支撑 | [方法、证明与反例](四卡地质渲染创新点建议.md) · [审稿复核](地质渲染审稿复核.md) |
| 选择哪些论文方法和近年基线 | [近期对照与实现范围](refine-logs/RECENT_BASELINES.md) · [文献导读](四卡地质渲染文献导读.md) |
| 每组实验如何执行、统计和否证 | [实验方案](refine-logs/EXPERIMENT_PLAN.md) · [进度与本地验算](refine-logs/EXPERIMENT_TRACKER.md) |
| 选择对照、消融、数据、指标与机时 | [实验矩阵](outputs/geo-matrix-20261222/四卡地质渲染实验矩阵.xlsx) · [清单](outputs/geo-matrix-20261222/GPU回放清单.csv) · [交互状态](outputs/geo-matrix-20261222/交互状态序列.csv) · [分组](outputs/geo-matrix-20261222/真实模型分组清单.csv) |
| 上传哪个包，如何回收结果 | [服务器包](outputs/v100s-pilot/geo-v100s.tar.gz) · [部署和排错](deploy/v100s/README.md) |
| 综述与引文 | [Word](文献综述/地质三角网交互渲染文献综述.docx) · [PDF](文献综述/地质三角网交互渲染文献综述.pdf) · [引文记录](文献综述/引文核对与选文记录.csv) · [说明](文献综述/综述方法与引文说明.md) |
| 导入文献管理器 | [总库 BibTeX](地质渲染文献库.bib) · [RIS](地质渲染文献库.ris) · [实际引用 51 篇](文献综述/综述引用文献.bib) · [检索记录](地质渲染检索记录.md) |

## 先验证哪些内容

首次按部署说明用 CUDA 12.x devel 工具链编译 sm_70，确认同一节点四张卡。服务器解压到独立目录并进入 geo-v100s 后执行以下短测。R1 原包随附，R2 按第 4 节准备。

```bash
set -e
sha256sum -c SHA256SUMS
python3 verify_v3.py
bash run.sh probe
bash run.sh check R1 W5 8
bash research.sh switch R1 W7 60 time
bash research.sh feedback R1 W7 60 time
METHODS="H1 C0 Cfast C1" bash research.sh cache R1 W6 60 check
python3 batch.py --batch V06 --dataset R1
```

最后一行只预览，追加 --execute 执行。首轮 V01–V09 为 490 次逻辑回放，V03 与 V04 联动。正式批次按第 7 节执行，读取 replays.csv 和 paired.csv。优先看单卡对固定布局、cycle 对 greedy、C1 对 H1 和 Cfast。T32 的反馈条带、反例分离及 T41 的轻量对照独立于清单。T31–T43 仍有大状态、强对照、多粒度真实回包与联测待实现。当前无 V100S 性能数据。

## 版本与范围

当前版本以 V3 的固定文件名和 191100 快照为准。旧版“初版”、V2 方案及 161244 快照保留用于追溯，原 check_ideas.py 和 check_revision.py 对应早期假设。V3 核验入口为 `python3 deploy/v100s/verify_v3.py`。工作簿含 15 组实验、18 组方法定义、12 个消融和 12 项指标。模型理论界、CPU 逻辑字节与真实设备时间分别记录。研究资料已同步到本工作区，服务器包由 deploy/v100s/package.py 按文件清单构建。
