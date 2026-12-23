# 项目成果清单

2026-12-23　[项目入口](README.md) · [实验进度](refine-logs/EXPERIMENT_TRACKER.md)

本清单保留当前研究资料与复现实验所需的原始记录。早期提案、过程文件、旧清单快照和旧研究打包件可在 Git 提交 `256bec7` 中查阅。实验设备固定为本机四卡 RTX 4090。结果归档保留实验当时的内容与校验值；部署包由当前源码重新生成。

## V4　多租户云渲染

| 范围 | 资料与复核 |
|---|---|
| 研究主线 | [数据分配与交互感知调度](四卡地质渲染创新点建议.md) · [相近工作](refine-logs/RECENT_BASELINES.md) · [M00–M43](refine-logs/EXPERIMENT_PLAN.md) · [审稿复核](地质渲染审稿复核.md) |
| M00 真机容量预实验 | [报告](outputs/rtx4090-cloud-20261223/多租户容量预实验.md) · [逐轮](outputs/rtx4090-cloud-20261223/rounds.csv) · [逐租户](outputs/rtx4090-cloud-20261223/tenants.csv) · [两卡和四卡原始数据](outputs/rtx4090-cloud-20261223/requests.csv.gz) · [三卡补测](outputs/rtx4090-cloud-20261223/three/) |
| 服务器端探针 | [启动](deploy/rtx4090/cloud/run.sh) · [断块生成和绘制](deploy/rtx4090/cloud/blocks.cu) · [并发回放](deploy/rtx4090/cloud/replay.py) · [离线复核](deploy/rtx4090/cloud/audit.py) · [部署](deploy/rtx4090/README.md) |

## V3　历史实验成果

| 范围 | 报告与数据 | 运行与核验 |
|---|---|---|
| 预实验及启动评估 | [部署与短测](outputs/rtx4090-pilot/四卡服务器部署与验证记录.md) · [启动评估](outputs/rtx4090-pilot/本地四卡全量实验启动评估.md) · [补测原始记录](outputs/rtx4090-pilot/geo-preflight-rtx4090-20261222.tgz) | [打包脚本](deploy/rtx4090/package.py) · [短测归档](outputs/rtx4090-pilot/geo-results-rtx4090-20261222.tgz) |
| V01–V09 正式验证 | [490 条全量报告](outputs/rtx4090-full-20261222/四卡全量实验报告.md) · [七张统计表](outputs/rtx4090-full-20261222/tables/) | [批次执行](outputs/rtx4090-full-20261222/full.sh) · [逐帧复核](outputs/rtx4090-full-20261222/audit.py) |
| 第三章分段、密度与切换诊断 | [报告及五张统计表](outputs/rtx4090-ch3-diagnosis/第三章多卡收益条件与路线建议.md) · [原始归档](outputs/rtx4090-ch3-diagnosis/measurements.tgz) · [校验文件](outputs/rtx4090-ch3-diagnosis/measurements.tgz.sha256) | [分段](outputs/rtx4090-ch3-diagnosis/run.sh) · [密度](outputs/rtx4090-ch3-diagnosis/scale.sh) · [切换](outputs/rtx4090-ch3-diagnosis/switch_test.sh) · [重算](outputs/rtx4090-ch3-diagnosis/analyze.py) |
| 第三章 3.61 亿面短测 | [路线评估](outputs/rtx4090-ch3-capacity/大场景与多会话路线评估.md) · [单卡和四卡](outputs/rtx4090-ch3-capacity/summary.csv) · [单卡优化](outputs/rtx4090-ch3-capacity/direct_summary.csv) | [运行](outputs/rtx4090-ch3-capacity/run.sh) · [重算](outputs/rtx4090-ch3-capacity/summarize.py) · [逐帧 CSV、日志和 CUDA 源码](outputs/rtx4090-ch3-capacity/) |

两组第三章补测独立于正式验证。容量探针通过运行脚本读取密度诊断中的 `scale.cu`，复跑时需保留两个目录的相对位置。各报告末尾列出离线复核步骤。

## V3 资料、部署及正式实验文件登记

| Timestamp | Skill | File | Stage | Description |
|-----------|-------|------|-------|-------------|
| 2026-12-22 20:06 | /experiment-plan | outputs/geo-matrix-20261222/GPU回放清单.csv | implementation | V3 490 次逻辑回放，400 计时、80 校验、10 标定 |
| 2026-12-22 20:06 | /experiment-plan | outputs/geo-matrix-20261222/交互状态序列.csv | implementation | 25 组模型与脚本组合，10,272 个状态 |
| 2026-12-22 20:06 | /experiment-plan | outputs/geo-matrix-20261222/四卡地质渲染实验矩阵.xlsx | implementation | 7 张工作表，15 组研究实验和 12 项消融 |
| 2026-12-22 20:06 | /experiment-plan | outputs/geo-matrix-20261222/真实模型分组清单.csv | implementation | 1,012 个原始对象，核对既有映射 |
| 2026-12-22 20:06 | /experiment-plan | refine-logs/EXPERIMENT_PLAN.md | implementation | V3 实验方案与统计口径 |
| 2026-12-22 20:06 | /experiment-plan | refine-logs/EXPERIMENT_TRACKER.md | implementation | V3 执行登记与验算 |
| 2026-12-22 20:06 | /experiment-plan | refine-logs/RECENT_BASELINES.md | implementation | 近期对照来源与机制适配 |
| 2026-12-22 20:06 | /experiment-plan | README.md | implementation | V3 研究资料与引用核对 |
| 2026-12-22 20:06 | /experiment-plan | 四卡地质渲染创新点建议.md | implementation | V3 研究资料与引用核对 |
| 2026-12-22 20:06 | /experiment-plan | 四卡地质渲染文献导读.md | implementation | V3 研究资料与引用核对 |
| 2026-12-22 20:06 | /experiment-plan | 地质渲染审稿复核.md | implementation | V3 研究资料与引用核对 |
| 2026-12-22 20:06 | /experiment-plan | 地质渲染文献库.bib | implementation | V3 研究资料与引用核对 |
| 2026-12-22 20:06 | /experiment-plan | 地质渲染文献库.ris | implementation | V3 研究资料与引用核对 |
| 2026-12-22 20:06 | /experiment-plan | 地质渲染检索记录.md | implementation | V3 研究资料与引用核对 |
| 2026-12-22 20:06 | /literature-review | 文献综述/图1_绘制与合成累计耗时.png | implementation | V3 综述与引文，51 篇实际引用 |
| 2026-12-22 20:06 | /literature-review | 文献综述/地质三角网交互渲染文献综述.md | implementation | V3 综述与引文，51 篇实际引用 |
| 2026-12-22 20:06 | /literature-review | 文献综述/引文核对与选文记录.csv | implementation | V3 综述与引文，51 篇实际引用 |
| 2026-12-22 20:06 | /literature-review | 文献综述/综述引用文献.bib | implementation | V3 综述与引文，51 篇实际引用 |
| 2026-12-22 20:06 | /literature-review | 文献综述/综述方法与引文说明.md | implementation | V3 综述与引文，51 篇实际引用 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/.gitignore | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/Dockerfile | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/README.md | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/batch.py | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/cache.cu | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/cpu_checks.csv | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/feedback.cu | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/geometry.hpp | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/package.py | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/partition.py | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/policy.py | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/prepare.py | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/probe.cu | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/render.cu | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/report.py | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/research.sh | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/run.sh | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/separate.py | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/summarize.py | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/switch.cu | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/transfer.cuh | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/tree.py | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/v3_cpu_checks.csv | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/verify_v3.py | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/partitions/R1.part | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 20:06 | /experiment-plan | deploy/rtx4090/partitions/R2.part | implementation | 四卡验证源文件、分区与计量说明 |
| 2026-12-22 21:12 | /experiment-plan | outputs/rtx4090-pilot/四卡服务器部署与验证记录.md | implementation | 四卡 RTX 4090 部署与短测验证记录 |
| 2026-12-22 21:12 | /experiment-plan | outputs/rtx4090-pilot/geo-results-rtx4090-20261222.tgz | implementation | 本次服务器验证结果归档 |
| 2026-12-22 21:12 | /experiment-plan | outputs/rtx4090-pilot/geo-results-rtx4090-20261222.tgz.sha256 | implementation | 结果归档 SHA-256 |
| 2026-12-22 22:26 | GPU | outputs/rtx4090-full-20261222/四卡全量实验报告.md | results | RTX 4090 主机中转，V01–V09 全部 490 条回放与结论 |
| 2026-12-22 22:26 | GPU | outputs/rtx4090-full-20261222/tables/ | results | coverage、checks、replays、paired、switch、strata 和 cache_pairs 七张 CSV |
| 2026-12-22 22:26 | GPU | outputs/rtx4090-full-20261222/geo-full-rtx4090-20261222.tgz | results | 原始日志、结果、源代码、轨迹及分区，模型另备 |
| 2026-12-22 22:26 | GPU | outputs/rtx4090-full-20261222/geo-full-rtx4090-20261222.tgz.sha256 | results | 全量结果归档 SHA-256 |
| 2026-12-22 22:26 | GPU | outputs/rtx4090-full-20261222/full.sh | implementation | 本地四卡分批执行脚本 |
| 2026-12-22 22:26 | GPU | outputs/rtx4090-full-20261222/audit.py | verification | 逐帧复核及七张统计表重算 |
