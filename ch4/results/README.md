# 第四章实验记录

本目录保存第四章已完成的测量与核验记录。31 模型记录在 [`model-library-31/`](model-library-31/)，四卡区间、联合放置、表池准入和持续到达记录在 [`verification/`](verification/)。各批 `config.json` 保存程序、输入与设备的摘要，`SHA256SUMS` 保存记录文件的校验值。

## 31 模型记录

| 路径 | 内容 |
|---|---|
| [`model-library-31/calibration/`](model-library-31/calibration/) | 供滚动与复算共用的 P1 校准输入 |
| [`model-library-31/fixed/`](model-library-31/fixed/) | 原放置三轮短测 |
| [`model-library-31/balanced/`](model-library-31/balanced/) | 均衡放置三轮短测，含全同步逐周期记录 |
| [`model-library-31/confirm75/`](model-library-31/confirm75/) | 75% 同步 60 个种子的长测 |
| [`model-library-31/paired/`](model-library-31/paired/) | 建表时机 100 对复测，含逐帧与逐周期原件 |
| [`model-library-31/ablation/`](model-library-31/ablation/) | 高同步调度消融 240 轮，含逐帧与逐周期原件 |
| [`model-library-31/placement31/`](model-library-31/placement31/) · [`placement31-6/`](model-library-31/placement31-6/) | 31 模型、31 会话的 12 ms 与 6 ms 余量补充对照 |
| [`model-library-31/20261231/`](model-library-31/20261231/) · [`20270101/`](model-library-31/20270101/) | 测量时的驱动源码归档与版本表 |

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
