# 第四章实验入口

所有命令从仓库根目录执行。CPU 复算使用 `make -C ch4 check`；GPU 重测需要四张空闲的 RTX 4090、CUDA 13.2 与对应模型。核心测量源码在 [`../src/`](../src/)，记录在 [`../results/`](../results/)。为保持已记录批次的源码摘要与驱动行为，测量驱动保留在 `../src/` 中，本页给出调用命令。

部分已记录驱动按 `src/model-library-31/实测/` 定位校准和放置文件；该路径是指向 `results/model-library-31/` 的兼容链接。试跑、绘图和临时输出写入仓库根目录的 `runs/`。

## 入口一览

| 实验 | 测量与复算入口 | 记录 |
|---|---|---|
| 62 会话滚动调度 | [rolling.py](../src/model-library-31/rolling.py)、[rolling.cu](../src/model-library-31/rolling.cu)、[verify_rolling.py](../tests/model-library-31/verify_rolling.py) | [results/model-library-31/](../results/model-library-31/) |
| [补充实验](../docs/补充实验.md) | [串行入口](supplement.py)、[工作负载](../src/supplement/design.py)、[逐帧复算](../tests/supplement/verify_study.py)、[迁移核验](../tests/supplement/verify_migration.py) | [results/supplement/](../results/supplement/) |
| 31 用户放置对照 | [experiment.py](../src/model-library-31/experiment.py)、[verify.py](../tests/model-library-31/verify.py) | [placement31](../results/model-library-31/placement31/)、[placement31-6](../results/model-library-31/placement31-6/) |
| 四卡区间核验 | [run_ranges.py](../src/verification/run_ranges.py)、[verify_ranges.py](../src/verification/verify_ranges.py) | [results/verification/](../results/verification/) |
| 联合放置 | [joint_placement.py](../src/verification/joint_placement.py)、[joint_replay.py](../src/verification/joint_replay.py) | [joint.csv](../results/verification/joint.csv)、[joint-replay](../results/verification/joint-replay/) |
| 表池准入与持续到达 | [pool_replay.py](../src/verification/pool_replay.py)、[stream_replay.py](../src/verification/stream_replay.py) | [pool-replay](../results/verification/pool-replay/)、[stream-replay](../results/verification/stream-replay/) |
| 双历史 CPU 核验 | [history_tiles.py](../tests/verification/history_tiles.py) | [实验设计](../docs/实验设计.md) |

## 检查与重测

在仓库根目录执行：

```bash
make -C ch4 check
```

四卡实测的重测命令与输入说明见[四卡实测](../docs/四卡实测.md)。第四章程序沿用第三章的渲染器与轨迹文件，相关路径均指向仓库内的 `ch3/`。

### 双覆盖预算

`make -C ch4 check` 只依赖 Python 标准库，核对已保存的四卡分配、双覆盖、最小单卡字节及有限掩码。重新求解整数规划时，另在 Python 环境安装 `highspy==1.11.0` 及其依赖，再从仓库根目录执行以下命令，使用新的输出文件名。

```bash
mkdir -p runs
python3 -B ch4/src/verification/verify_cover.py --solve runs/repeat-cover.csv
python3 -B ch4/src/verification/joint_placement.py --solve runs/repeat-joint.csv
```

多用户联合放置从已保存的区间计数、逐卡配额和固定视图次序生成。每人分配写为「切点/卡对掩码」，掩码第 $g$ 位对应卡 $g$，切点 64 表示两张整表。独立复核各项字节和最长前缀时无需整数规划求解器。

### 联合放置的四卡回放

使用下文 31 模型重测的几何输入和四张空闲的 RTX 4090。先按 12 GB 档的逐卡配额重建分配，再核对各卡实际显存、逐像素检查、选卡、队内位置和逐用户响应。计时采用预装状态。复算仓库内的完整批次和首次中断记录时执行 `python3 -B ch4/analysis/verification/joint_report.py`。重测使用新目录。

```bash
mkdir -p runs
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -Xcompiler=-ffp-contract=off -Ich3/src/renderer -Ich3/src/clipping ch4/src/verification/joint_replay.cu -o runs/ch4-joint-replay
python3 -B ch4/src/verification/joint_replay.py runs/repeat-joint --worker runs/ch4-joint-replay
python3 -B ch4/src/verification/joint_replay.py runs/repeat-joint
```

### 热点表池的成批准入与持续到达

使用与联合放置相同的模型、轨迹和四张空闲的 RTX 4090。CPU 复算直接执行 `make -C ch4 check`。下列命令在仓库根目录重测两组实验。每个 GPU 命令使用新目录，后续 `--save` 仅在该新目录首次复算时使用，再次复核时去掉该参数。绘图从仓库内的持续到达记录取数，依赖 Matplotlib 和中文字体。

```bash
mkdir -p runs
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -Xcompiler=-ffp-contract=off -Ich3/src/renderer -Ich3/src/clipping ch4/src/verification/pool_replay.cu -o runs/ch4-pool-replay
python3 -B ch4/src/verification/pool_replay.py runs/repeat-pool --worker runs/ch4-pool-replay
python3 -B ch4/analysis/verification/pool_report.py runs/repeat-pool --save
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -Xcompiler=-ffp-contract=off -Ich3/src/renderer -Ich3/src/clipping ch4/src/verification/stream_replay.cu -o runs/ch4-stream-replay
python3 -B ch4/src/verification/stream_replay.py runs/repeat-stream --worker runs/ch4-stream-replay
python3 -B ch4/analysis/verification/stream_report.py runs/repeat-stream --save
python3 -B ch4/analysis/verification/plot_admission.py --font /path/to/NotoSansCJKsc-Regular.otf
```

旧版在线程序和四批各 60 个种子的汇总见[2026 年 12 月 31 日归档](../results/verification/stream-20261231/)。现行 `focal_online.cu` 会在检查人数上限前分配申请号、抽取视图。持续到达复测预先生成完整申请序列，按当期可见事件处理，每次申请的准入结果和拒绝原因保存在 `decisions.csv`。原因码 0 为接纳，1 为人数上限，2 为逐卡字节不足，3 为视图槽位上限。

### 候选表构造与图像核验

直接运行[核验脚本](../tests/verification/verify_candidates.py)可在 CPU 上复核[三种构造的实测记录](../results/verification/candidates.csv)与[高度次序统计](../results/verification/order.csv)。如需在四张空闲的 RTX 4090 上重测，在仓库根目录提供 REGIS II 和七界面模型的几何文件。

```bash
python3 -B ch4/tests/verification/verify_candidates.py runs/repeat-candidates --inputs /tmp/ch3/cells.bin runs/region-library-31/G_08_01.bin
```

### 31 模型实测数据的 CPU 核验与重绘

[实测目录](../results/model-library-31/)保存每批的环境和源码摘要、分卡会话、计时前核验记录、逐轮汇总和逐用户记录，`blocks.csv` 中含原始计时 ZIP 的 SHA-256。CPU 检查重建会话放置和回放顺序，逐用户核算迟到上限并重算跨轮统计。重绘需 Matplotlib 和思源黑体或 Noto Sans CJK SC 字体。

配对复测的 200 份、调度消融的 240 份原始日志随仓库保存。逐帧复算程序直接读取包内日志，重放四卡的全部决策，并对照逐轮和逐用户记录。原三轮短测与 60 种子长测的逐帧原件保存在测量机的 `runs/` 下，复算用下一节的命令。

```bash
python3 -B ch4/analysis/model-library-31/rolling_report.py
python3 -B ch4/tests/model-library-31/verify_rolling.py ch4/results/model-library-31/paired
python3 -B ch4/tests/model-library-31/verify_rolling.py ch4/results/model-library-31/ablation
python3 -B ch4/analysis/model-library-31/plot_rolling.py --font /path/to/NotoSansCJKsc-Regular.otf
```

### 31 模型、62 会话重测

在仓库根目录执行。需要四张空闲的 RTX 4090、CUDA 13.2、Python 3.12 和[清单](../src/model-library-31/models.csv)中的全部几何文件。默认从 `/tmp/ch3` 读取 `cells.bin` 和 `dgm/cells.bin`，从 `runs/region-library-31` 读取其余 29 个同名二进制文件。可用 `--dutch` 和 `--library` 指定其他位置。程序逐个检查 SHA-256，统一使用[已保存的 P1 校准记录](../results/model-library-31/calibration/)。

```bash
mkdir -p runs
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -Xcompiler=-ffp-contract=off -Ich3/src/renderer -Ich3/src/clipping ch4/src/model-library-31/rolling.cu -o runs/ch4-rolling
python3 -B ch4/src/model-library-31/rolling.py runs/repeat-fixed --layout fixed --first-seed 41001 --seeds 3
python3 -B ch4/src/model-library-31/rolling.py runs/repeat-balanced --layout balanced --first-seed 41001 --seeds 3
python3 -B ch4/src/model-library-31/rolling.py runs/repeat-confirm --layout balanced --first-seed 72001 --seeds 60 --steps 3600 --modes sync75 --policies rolling
python3 -B ch4/src/model-library-31/rolling.py runs/repeat-paired --layout balanced --first-seed 83001 --seeds 20 --steps 180 --policies immediate rolling
python3 -B ch4/src/model-library-31/rolling.py runs/repeat-ablation --layout balanced --first-seed 84001 --seeds 20 --steps 180 --modes sync75 together --policies rolling no_feedback no_margin no_feedback_no_margin mean count
```

每次重测指定新目录。为保证各条件可配对，四张卡一次只跑一项。每个完成的实验块在输出目录保留一份编号 ZIP，含四卡逐帧和逐周期日志，摘要写入 `blocks.csv`。复算只使用 CPU，读取编号 ZIP，首次写出 `summary.csv` 与 `users.csv`，再次执行会逐项核对。运行中的目录可用 `--partial` 只读检查已完成的实验块。

```bash
python3 -B ch4/tests/model-library-31/verify_rolling.py runs/repeat-fixed
python3 -B ch4/tests/model-library-31/verify_rolling.py runs/repeat-balanced
python3 -B ch4/tests/model-library-31/verify_rolling.py runs/repeat-confirm
python3 -B ch4/tests/model-library-31/verify_rolling.py runs/repeat-paired
python3 -B ch4/tests/model-library-31/verify_rolling.py runs/repeat-ablation
```

长序列遇到进程中断时，保留原目录，依据 `blocks.csv` 中最后一个完整记录，从下一种子另开目录运行到原定终点。每个种子都从头回放。合并命令要求完整的连续种子列表，检查程序、输入、校准、绑定和逐像素核验清单一致，并在新目录保留原始 ZIP、来源目录名和原编号。示例中第一批已完成 72001–72003。

```bash
python3 -B ch4/src/model-library-31/rolling.py runs/continuation --layout balanced --first-seed 72004 --seeds 57 --steps 3600 --modes sync75 --policies rolling
python3 -B ch4/tests/model-library-31/verify_rolling.py runs/joined --parts runs/repeat-confirm runs/continuation
```

本次测量的两个短测目录为 `runs/rolling-fixed-dev`、`runs/rolling-balanced-dev`，长测两个来源目录为 `runs/rolling-confirm75` 和 `runs/rolling-confirm75-72004`，合并后为 `runs/rolling-confirm75-complete`。配对复测目录为 `runs/rolling-paired-20270101`。P1 校准来自 `runs/multimodel-31-62-online6-20261231`。在每批完成逐帧复算后，使用 `rolling_report.py --case 名称 --export 目录` 保存记录，名称依次为 `fixed`、`balanced`、`confirm75`、`paired`。已有文件内容不同时导出程序会停止。

62 会话长测结束后，修正了独立的 31 用户放置函数，并在该程序中记录余量。62 会话驱动中也将配置字典改为字面量写法。两份测量时的原始程序以 gzip 保存，复核时按[版本表](../results/model-library-31/20261231/versions.csv)分别比对原程序与当前程序。62 会话实验使用 `experiment_sessions.py` 中的分配方法。配对复测使用更正后的驱动，CUDA 可执行文件与原三轮短测相同。

消融使用新编译的四卡程序，重测前须重新编译。消融前的驱动和 CUDA 源码按[第二份版本表](../results/model-library-31/20270101/versions.csv)归档。核验时按整批版本回溯，校准、轨迹、渲染器与模型清单仍按原始摘要核对。本次消融保存在 `runs/rolling-ablation-20270101`，完成逐帧复算后通过 `rolling_report.py --case ablation --export runs/rolling-ablation-20270101` 归档。

### 补充实验

在仓库根目录执行。以下命令使用已保存的 P1 校准。三策略长测复用上文的 `runs/ch4-rolling`。后续各批默认从 `/tmp/ch3` 读取荷兰模型，从 `runs/region-library` 读取其余 128 个瑞士窗口。驱动按[清单](../src/model-library/models.csv)核对几何 SHA-256。测量前分别在两种投影、180 个编辑位置核对单键起始、单键更新、切换建表和候选表更新，每个会话执行 1,440 次图像比对。

```bash
python3 -B ch4/tests/supplement/check_design.py
python3 -B ch4/analysis/supplement/transfer.py
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -Xcompiler=-ffp-contract=off -Ich3/src/renderer -Ich3/src/clipping ch4/src/supplement/worker.cu -o runs/ch4-supplement
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -Xcompiler=-ffp-contract=off -Ich3/src/renderer -Ich3/src/clipping ch4/src/supplement/migration.cu -o runs/ch4-move
python3 -B -u ch4/src/model-library-31/rolling.py runs/repeat-feedback --worker runs/ch4-rolling --layout balanced --steps 3600 --first-seed 87001 --seeds 60 --modes sync75 --policies immediate rolling no_feedback
python3 -B -u ch4/experiments/supplement.py runs/repeat-supplement --feedback runs/repeat-feedback
```

串行入口用于首次采集并归档，目标批次目录必须是新目录。若长测仍在运行，可在最后一行加 `--after-pid` 和长测 Python 进程号，按实际进程退出时间接续。长测逐帧复核后，依次采集 `duration`、`coarse`、`margin`、`cross`、`basin`、`catalog`、`migration`、`fine`、`boundary`、`capacity`、`margin-long`。加 `--only` 可以指定其中的批次。段长、粗扫、完整目录和迁移先用单独种子试跑，试跑数据保存在名称以 `-pilot` 结尾的目录。每批完成后校验逐帧记录并导出紧凑归档。每批的 `-tables` 目录保存汇总表与配对差。遇到错误时记录失败批次，继续其他可独立执行的批次。导出时若发现已有归档内容不同，程序会停止该批的导出。

本次三策略长测原始目录为 `runs/ch4-feedback-long-20270101`，首次段长试跑在 `runs/ch4-supplement-20270101/duration-pilot`。长测中断后从首个缺少策略的种子起重测整组，向串行入口提供原始目录和同一可执行文件，程序用上文的 `--parts` 合并。续测和后续批次位于 `runs/ch4-series-20270101`，队列进度在 `runs/ch4-series-20270101.log`，各批另有同名日志。

**独立验收与保留实测数据。** 在仓库根目录执行下列 CPU 命令。第一条按总日志中的 `Verified` 记录逐批复核实测文件的 SHA-256、逐人摘要和统计表，生成可移动的 `evidence.tar.gz`、逐批原始包、外部校验值与 `status.md`。采集期间可加 `--pid` 指定串行入口的实际进程号，按批更新直到采集进程退出。三策略长测原始包保留首次与续测两部分。用户超限的运行保留在分母中。第二条独立要求全部 12 个正式批次均已归档并可复算。任一命令在缺批时均返回非零退出码。日常 `make -C ch4 check` 允许部分批次尚未采集，会列出待补清单。

```bash
python3 -B ch4/analysis/supplement/evidence.py runs/ch4-series-20270101 --feedback runs/ch4-feedback-long-20270101 --out /mnt/data/ch4-20270101
python3 -B ch4/tests/supplement/check_design.py --require-complete
```

完整段长实验复算时使用 `python3 -B ch4/analysis/supplement/payback.py runs/ch4-series-20270101/duration --out runs/ch4-series-20270101/duration-payback`。首次累计节时转正帧号从建表帧起按 1 计，从未转正记 0。仅有试跑目录时加 `--pilot` 并另选输出目录。

本次恢复使用下列命令。第一行启动续测，后两行用于只读核对。长测的临时统计只取已经完成的三策略配对组。

```bash
python3 -B -u ch4/experiments/supplement.py runs/ch4-series-20270101 --feedback runs/ch4-feedback-long-20270101 --feedback-worker runs/ch4-rolling-ablation
python3 -B ch4/analysis/supplement/report.py feedback75 --partial runs/ch4-feedback-long-20270101 runs/ch4-series-20270101/feedback75-restart-87036
python3 -B ch4/tests/supplement/verify_study.py runs/ch4-supplement-20270101/duration-pilot --partial
```

单批独立复测可直接运行测量、复算程序。以下例子把输出留在新目录中。普通批次从中断恢复时，向 `measure.py` 传入 `--resume-from 原始目录`，输出指向另一个新目录。程序复核环境、输入、绑定及计时摘要，只复制完整种子。热点迁移整批重跑。

```bash
python3 -B -u ch4/src/supplement/measure.py duration runs/repeat-duration
python3 -B ch4/tests/supplement/verify_study.py runs/repeat-duration
python3 -B -u ch4/src/supplement/migration.py runs/repeat-migration
python3 -B ch4/tests/supplement/verify_migration.py runs/repeat-migration
```

首次归档给复算命令加 `--export`。细扫、边界复测和容量确认的 `--sizes` 分别由 `capacity.py fine`、`capacity.py boundary`、`capacity.py capacity` 给出，串行入口会读取并校验所依赖的开发批次。以下命令使用已归档批次，无需 GPU。

```bash
python3 -B ch4/analysis/supplement/capacity.py fine
python3 -B ch4/analysis/supplement/report.py feedback75
python3 -B ch4/analysis/supplement/report.py duration
python3 -B ch4/analysis/supplement/report.py migration
```

历史参数对照可用 `python3 -B ch4/analysis/supplement/transfer.py --extract runs/multimodel-130-20261231` 从原始日志重新提取。程序先检查旧驱动和全部 36 轮原始记录，再复核 12 轮固定方法对照的绑定、帧数和累计服务时间。重绘使用 `python3 -B ch4/analysis/supplement/plot_transfer.py --font /path/to/NotoSansCJKsc-Regular.otf`。

### 31 模型、31 会话的补充对照

每个模型只有一个用户，可在两份几何副本之间选卡。[12 ms 余量批次](../results/model-library-31/placement31/)和[6 ms 余量批次](../results/model-library-31/placement31-6/)包含逐帧原件。CPU 复算从最终分卡结果重新计算每张卡的周期负载。重测时使用与 62 会话相同的模型目录，目录中还需有对应的 `models.csv`。

```bash
mkdir -p runs
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -Xcompiler=-ffp-contract=off -Ich3/src/renderer -Ich3/src/clipping ch4/src/model-library-31/library.cu -o runs/ch4-replica
for margin in 12 6
do
  run_dir="runs/repeat-placement31-$margin"
  FEASIBLE_MARGIN="$margin" python3 -B ch4/src/model-library-31/experiment.py runs/ch4-replica /tmp/ch3 runs/region-library-31 "$run_dir" --policies count_key,count_table,feasible
  FEASIBLE_MARGIN="$margin" python3 -B ch4/tests/model-library-31/verify.py "$run_dir" --policies count_key,count_table,feasible
done
```
