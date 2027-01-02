# 第四章实验记录

本目录保存第四章已完成的测量与核验记录。31 模型记录在 [`model-library-31/`](model-library-31/)，四卡区间、联合放置、表池准入和持续到达记录在 [`verification/`](verification/)。各批 `config.json` 保存程序、输入与设备的摘要，`SHA256SUMS` 保存记录文件的校验值。

## 31 模型记录

| 路径 | 内容 |
|---|---|
| [`model-library-31/calibration/`](model-library-31/calibration/) | 供滚动与复算共用的 P1 校准输入 |
| [`model-library-31/fixed/`](model-library-31/fixed/) | 原放置三轮短测 |
| [`model-library-31/balanced/`](model-library-31/balanced/) | 均衡放置三轮短测，含全同步逐周期记录 |
| [`model-library-31/confirm75/`](model-library-31/confirm75/) | 75% 同步 60 个种子的长测 |
| [`model-library-31/feedback75/`](model-library-31/feedback75/) | 仅段首、逐周期、关闭反馈，60 个配对种子，180 轮，40,176,000 帧。首次中断见 attempts.csv |
| [`model-library-31/paired/`](model-library-31/paired/) | 建表时机 100 对复测，含逐帧与逐周期原件 |
| [`model-library-31/ablation/`](model-library-31/ablation/) | 高同步调度消融 240 轮，含逐帧与逐周期原件 |
| [`model-library-31/placement31/`](model-library-31/placement31/) · [`placement31-6/`](model-library-31/placement31-6/) | 31 模型、31 会话的 12 ms 与 6 ms 余量补充对照 |
| [`model-library-31/20261231/`](model-library-31/20261231/) · [`20270101/`](model-library-31/20270101/) | 测量时的驱动源码归档与版本表 |

## 补充实验记录

12 批共 4,340 轮、204,403,600 帧，逐人记录 415,420 份。配对长测位于上表的 `feedback75/`，其余 11 批位于本目录的 `supplement/`。由仓库根目录运行 `python3 -B ch4/tests/supplement/check_design.py --require-complete` 检查是否齐全。下表轮数包括用户超限的有效实验轮。

| 实验 | 正式记录 | 轮数 | 正文 |
|---|---|---:|---|
| 三策略配对长测 | [feedback75](model-library-31/feedback75/) | 180 | 4.5.5 |
| 安全余量与反馈 | [短测](supplement/margin/) · [长测](supplement/margin-long/) | 400 + 200 | 4.5.6 |
| 视图段长 | [duration](supplement/duration/) | 900 | 4.5.7 |
| 并发扫描与确认 | [粗扫](supplement/coarse/) · [细扫](supplement/fine/) · [人数锁定](supplement/capacity-lock.json) · [边界短测](supplement/boundary/) · [长测](supplement/capacity/) | 270 + 570 + 240 + 180 | 4.5.8 |
| 参数迁移与目录 | [跨区域](supplement/cross/) · [同盆地](supplement/basin/) · [完整目录](supplement/catalog/) | 200 + 200 + 600 | 4.5.9 |
| 热点迁移 | [migration](supplement/migration/) | 400 | 4.5.12 |

[长测分窗明细](supplement/margin-long-windows.csv)是开启反馈的 100 轮逐帧记录的追加分析，按余量与种子列出每轮最初两个周期、余下各阶段的迟到帧数及原始包摘要。该表与[逐会话尾延迟](supplement/feedback-sessions/)均复用正式回放，未增加独立轮数。

[放置复算](supplement/placement/)保存 16 组输入的五档切点网格和另外 48 个条件下的 432 份分配方案。[长测周期诊断](supplement/feedback-ticks/)保存 180 轮预测误差和所有出现迟到的单卡周期。使用 `python3 -B ch4/analysis/supplement/feedback_ticks.py --raw runs/ch4-series-20270101/feedback75-joined` 可从逐帧包复算并逐字节比对。图表与统计解释见[补充实验](../docs/补充实验.md)。

[130 项目录 P1 校准](supplement/calibration130/)包括两副本的逐帧计时、放置、环境与摘要。[固定方法历史对照](supplement/transfer-replay/)保留原始文件摘要、36 轮汇总和其中 12 轮按模型分开的段首及更新累计计时，单位为 ns。可直接用 [transfer.py](../analysis/supplement/transfer.py) 在 CPU 上复算。

补测的每批原始 ZIP 保存在 `runs/` 下。完成逐帧校验后，三策略长测导出到 `model-library-31/feedback75/`，其余各批导出到 `supplement/<批次名>/`。每批有试验配置、设备清单、会话绑定、逐轮指标、逐用户记录和原始 ZIP 的 SHA-256。迁移实验另存空闲上传计时和交接事件。复核逐帧时间与决策需要原始 ZIP，仓库中的紧凑记录支持复核逐人达标和统计汇总。见[补充实验入口](../experiments/README.md#补充实验)。

## 四卡记录

| 路径 | 内容 |
|---|---|
| [`verification/run.txt`](verification/run.txt) · [`audit.csv`](verification/audit.csv) · [`cards.csv`](verification/cards.csv) · [`events.csv`](verification/events.csv) · [`history.csv.gz`](verification/history.csv.gz) · [`memory.csv`](verification/memory.csv) · [`resident.csv.gz`](verification/resident.csv.gz) | 两模型、四卡区间核验与 24 用户驻留回放 |
| [`verification/candidates.csv`](verification/candidates.csv) · [`candidates.json`](verification/candidates.json) · [`order.csv`](verification/order.csv) | 候选表构造、逐轮计时、图像核验与高度次序统计 |
| [`verification/cover.csv`](verification/cover.csv) | 双覆盖整数规划与逐卡求解结果 |
| [`verification/joint.csv`](verification/joint.csv) · [`joint-first/`](verification/joint-first/) · [`joint-replay/`](verification/joint-replay/) | 多用户联合放置分配、首次中断记录与完整四卡回放 |
| [`verification/pool-replay/`](verification/pool-replay/) | 成批准入与老用户对照 |
| [`verification/stream-replay/`](verification/stream-replay/) · [`stream-20261231/`](verification/stream-20261231/) | 持续到达复测与 2026 年 12 月 31 日旧版归档 |
| [`verification/admission.csv`](verification/admission.csv) | 各视图实测可用显存上限 |

## 核验与路径迁移

`make -C ch4 check` 在 CPU 上复算这些记录，并逐项核对源码、输入与结果摘要。记录内的源码摘要按完整文件内容计算。

2027 年 1 月 1 日整理目录时，`config.json` 与 `candidates.json` 中的 `ch4/code/...` 路径键改为当前布局。源码与输入的内容哈希、计时和逐用户记录均未改动；`SHA256SUMS` 只更新了 `config.json` 自身的摘要行。已记录驱动按原相对位置读取部分校准与放置文件，因此 [`../src/model-library-31/实测/`](../src/model-library-31/实测/) 是指向本目录 `model-library-31/` 的兼容链接。
