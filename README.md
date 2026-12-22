# 四卡地质模型交互渲染研究 V3

2026 年 12 月 22 日　计算机专业硕士学位论文实验工作区

研究场景为地层面和断层面的显隐、恢复与往返剖切。选择不透明表面作为主线，保持颜色、深度和图元编号逐像素一致。第三章研究布局切换对整段交互的影响，第四章推导旧图块可无损复用的条件，联合实验考察布局与回传开销的相互作用。

## 本轮结论

- **正式验证已完成。** 四张 RTX 4090 通过主机中转执行 V01–V09，共 490 条回放。45,600 个对照帧的颜色、深度和图元 ID 全部一致。原始 R1、R2 在全景和放大时均由单卡胜出，未观察到布局切换收益。
- **第四章的收益取决于交互方式。** 固定视角往返剖切时，四卡精确复用 C1 相对只传非空块的 H1，在 R1、R2 上分别降低成图 P95 11.45% 和 12.12%。频繁转向时，两模型的回传量下降，P95 和总耗时反而上升。
- **第三章已验证大负载下的加速潜力。** 独立短测中，人工细分到 3.61 亿面的 R2 全景下，原单卡与四卡 H1 的 P95 分别为 16.75 和 4.88 ms。另一组单卡对照省去冗余索引读取后为 15.24 ms。两组均未测试超显存场景，计时截至主卡成图。
- **下一步建议**先清点真实地质数据的紧凑存储量与逐帧访问量，实现分片驻留，并对照单卡分块加载与预取。优先检验 32–64 GB 单场景的延迟和迁移开销，百 GB、多视图和多会话另列。详见[进度与待验证条件](refine-logs/EXPERIMENT_TRACKER.md)。

## 当前资料

| 需要解决的问题 | 当前入口 |
|---|---|
| RTX 4090 四卡全量实验，490/490 已验收 | [全量报告](outputs/rtx4090-full-20261222/四卡全量实验报告.md) · [逐轮计时](outputs/rtx4090-full-20261222/tables/replays.csv) · [配对结果](outputs/rtx4090-full-20261222/tables/paired.csv) · [原始归档](outputs/rtx4090-full-20261222/geo-full-rtx4090-20261222.tgz) |
| 第三章多卡收益条件，独立探索性诊断 | [文献对照与路线建议](outputs/rtx4090-ch3-diagnosis/第三章多卡收益条件与路线建议.md) · [分段计时](outputs/rtx4090-ch3-diagnosis/stages.csv) · [密度扫描](outputs/rtx4090-ch3-diagnosis/scale.csv) · [切换测试](outputs/rtx4090-ch3-diagnosis/switch.csv) |
| 第三章如何扩大规模，单场景和多会话如何取舍 | [近年方法与路线评估](outputs/rtx4090-ch3-capacity/大场景与多会话路线评估.md) · [3.61 亿面短测](outputs/rtx4090-ch3-capacity/summary.csv) · [单卡优化对照](outputs/rtx4090-ch3-capacity/direct_summary.csv) |
| 哪两项结论最值得答辩，另外两项如何支撑 | [方法、证明与反例](四卡地质渲染创新点建议.md) · [审稿复核](地质渲染审稿复核.md) |
| 选择哪些论文方法和近年基线 | [近期对照与实现范围](refine-logs/RECENT_BASELINES.md) · [文献导读](四卡地质渲染文献导读.md) |
| 每组实验如何执行、统计和否证 | [实验方案](refine-logs/EXPERIMENT_PLAN.md) · [进度与本地验算](refine-logs/EXPERIMENT_TRACKER.md) |
| 选择对照、消融、数据、指标与机时 | [实验矩阵](outputs/geo-matrix-20261222/四卡地质渲染实验矩阵.xlsx) · [清单](outputs/geo-matrix-20261222/GPU回放清单.csv) · [交互状态](outputs/geo-matrix-20261222/交互状态序列.csv) · [分组](outputs/geo-matrix-20261222/真实模型分组清单.csv) |
| 部署与打包 | [部署和排错](deploy/rtx4090/README.md) · [打包脚本](deploy/rtx4090/package.py) |
| 四卡预实验与部署 | [部署与验证记录](outputs/rtx4090-pilot/四卡服务器部署与验证记录.md) · [启动评估](outputs/rtx4090-pilot/本地四卡全量实验启动评估.md) · [预实验归档](outputs/rtx4090-pilot/geo-results-rtx4090-20261222.tgz) |
| 综述与引文 | [Word](文献综述/地质三角网交互渲染文献综述.docx) · [PDF](文献综述/地质三角网交互渲染文献综述.pdf) · [引文记录](文献综述/引文核对与选文记录.csv) · [说明](文献综述/综述方法与引文说明.md) |
| 导入文献管理器 | [总库 BibTeX](地质渲染文献库.bib) · [RIS](地质渲染文献库.ris) · [实际引用 51 篇](文献综述/综述引用文献.bib) · [检索记录](地质渲染检索记录.md) |

## 在本机复现

实验设备固定为本机四卡 RTX 4090（CUDA 13.2、`sm_89`、主机中转）。可直接在 `deploy/rtx4090` 运行，或先执行 `python3 deploy/rtx4090/package.py` 生成 `outputs/rtx4090-pilot/geo-rtx4090.tar.gz` 后解压到空目录，进入 `geo-rtx4090` 做以下短测。R1、R2 均可用 `prepare.py` 下载准备，离线方式见[部署说明](deploy/rtx4090/README.md)第 4 节。

```bash
set -e
unset PYTHONPATH
export ARCH=sm_89  # 固定 RTX 4090
sha256sum -c SHA256SUMS
python3 verify_v3.py
python3 prepare.py R1
bash run.sh probe
bash run.sh check R1 W5 8
bash research.sh switch R1 W7 60 time
bash research.sh feedback R1 W7 60 time
METHODS="H1 C0 Cfast C1" bash research.sh cache R1 W6 60 check
python3 batch.py --batch V06 --dataset R1
```

最后一行只预览，追加 --execute 执行。首轮 V01–V09 为 490 次逻辑回放，V03 与 V04 联动。正式批次按第 7 节执行，读取 replays.csv 和 paired.csv。优先看单卡对固定布局、cycle 对 greedy、C1 对 H1 和 Cfast。T32 的反馈条带、反例分离及 T41 的轻量对照独立于清单。T31–T43 仍有大状态、强对照、多粒度真实回包与联测待实现。

## 版本与范围

[项目清单](MANIFEST.md)登记当前成果。V3 原始协议与回放清单保留设计时口径，进度以当前跟踪表为准。旧稿和阶段快照可从 Git 历史追溯。仓库根目录运行 `python3 deploy/rtx4090/verify_v3.py` 可验算离散模型。部署包由 `deploy/rtx4090/package.py` 生成，包含当前更新后的文档。
