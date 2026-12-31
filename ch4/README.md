# 第四章　面向多用户地质模型交互渲染的视图状态放置与帧时约束调度

本目录集中存放第四章的研究文档、文献物料和实验代码。第三章材料在仓库根目录的 [ch3/](../ch3/)。

主实验让 31 个模型的 62 个会话同时渲染。在 60 Hz 的时限下，比较模型副本放置、换视图时选择渲染方法和段内推迟建表的作用。四张卡各放一份全目录几何需要 22.06 GB/卡，叠加 P4 或 Q4 表后超过 25.25 GB。主实验按模型各放两份，四卡双覆盖只在四副本热点模型上测量。显存准入和表池实验用作系统对照。

均衡放置下，五档同步负载共做了 100 对独立于原三轮短测的配对复测，2,232,000 帧全部按时完成。75% 同步下，逐周期决策较仅段首决策节省 16.55% 的四卡累计服务时间，平均响应由 2.771 ms 降到 2.323 ms，P99 配对差中位数为 +0.459 ms。

长测仅考察 75% 同步下的逐周期决策，60 个种子的完整回放共 13,392,000 帧，全部按时完成。一次进程中断后从头重跑了对应种子。逐用户指标、两种中断计分口径和配对区间见[多模型负载均衡实测第 7–9 节](docs/多模型负载均衡.md)。

## 文档

- [研究方案](docs/研究方案.md)
- [相关工作](docs/相关工作.md)
- [实验设计](docs/实验设计.md)
- [四卡实测](docs/四卡实测.md)
- [多模型负载均衡实测](docs/多模型负载均衡.md)
- [双历史对照](docs/历史图块判定.md)

## 物料

- [参考文献（BibTeX）](materials/参考文献.bib)
- [调度决策图（SVG）](materials/调度决策.svg)
- [同步比例与滚动建表（SVG）](materials/同步比例与滚动建表.svg) · [PNG](materials/同步比例与滚动建表.png)
- [全同步建表时序（SVG）](materials/全同步建表时序.svg) · [PNG](materials/全同步建表时序.png)
- [建表时机配对复测（SVG）](materials/建表时机配对复测.svg) · [PNG](materials/建表时机配对复测.png)

## 代码

- [模型库代码](code/model-library/)：模型导出、场景构建、双副本实验与核验脚本
- [31 模型滚动调度](code/model-library-31/rolling.py) · [CUDA 工作进程](code/model-library-31/rolling.cu) · [独立逐帧复算](code/model-library-31/verify_rolling.py)
- [31 模型清单](code/model-library-31/models.csv) · [原放置短测](code/model-library-31/实测/fixed/) · [均衡放置短测](code/model-library-31/实测/balanced/) · [汇总核验](code/model-library-31/rolling_report.py)
- [75% 同步长测](code/model-library-31/实测/confirm75/) · [实验块与原始日志摘要](code/model-library-31/实测/confirm75/blocks.csv) · [逐用户记录](code/model-library-31/实测/confirm75/users.csv.gz)
- [建表时机的 100 对复测](code/model-library-31/实测/paired/) · [逐帧与逐周期原件](code/model-library-31/实测/paired/blocks.zip) · [逐轮汇总](code/model-library-31/实测/paired/summary.csv)
- [验证代码与记录](code/verification/)：两幅历史机会统计、区间表四卡核验、24 用户驻留回放及 CPU 复核
- [模型库清单](code/model-library/models.csv)
- [四卡实测记录](code/verification/区间实测/run.txt)
- [双覆盖整数规划与层数核验](code/verification/verify_cover.py) · [逐卡求解结果](code/verification/区间实测/cover.csv)

## 检查与重测

在仓库根目录执行：

```bash
make -C ch4 check
```

四卡实测的重测命令与输入说明见[四卡实测](docs/四卡实测.md)。第四章程序沿用第三章的渲染器与轨迹文件，相关路径均指向仓库内的 `ch3/`。

### 双覆盖预算

`make -C ch4 check` 只依赖 Python 标准库，核对已保存的四卡分配、双覆盖、最小单卡字节及有限掩码。重新求解整数规划时，另在 Python 环境安装 `highspy==1.11.0` 及其依赖，再从仓库根目录执行以下命令，使用新的输出文件名。

```bash
mkdir -p runs
python3 -B ch4/code/verification/verify_cover.py --solve runs/repeat-cover.csv
```

### 候选表构造与图像核验

直接运行[核验脚本](code/verification/verify_candidates.py)可在 CPU 上复核[三种构造的实测记录](code/verification/区间实测/candidates.csv)与[高度次序统计](code/verification/区间实测/order.csv)。如需在四张空闲的 RTX 4090 上重测，在仓库根目录提供 REGIS II 和七界面模型的几何文件。

```bash
python3 -B ch4/code/verification/verify_candidates.py runs/repeat-candidates --inputs /tmp/ch3/cells.bin runs/region-library-31/G_08_01.bin
```

### 31 模型实测数据的 CPU 核验与重绘

[实测目录](code/model-library-31/实测/)保存每批的环境和源码摘要、分卡会话、计时前核验记录、逐轮汇总和逐用户记录，`blocks.csv` 中含原始计时 ZIP 的 SHA-256。CPU 检查重建会话放置和回放顺序，逐用户核算迟到上限并重算跨轮统计。重绘需 Matplotlib 和思源黑体或 Noto Sans CJK SC 字体。

配对复测的 200 份原始日志随仓库保存。下面第二条命令直接读取包内日志，重放四卡的全部决策，并对照逐轮和逐用户记录。原三轮短测与 60 种子长测的逐帧原件保存在测量机的 `runs/` 下，复算用下一节的命令。

```bash
python3 -B ch4/code/model-library-31/rolling_report.py
python3 -B ch4/code/model-library-31/verify_rolling.py ch4/code/model-library-31/实测/paired
python3 -B ch4/code/model-library-31/plot_rolling.py --font /path/to/NotoSansCJKsc-Regular.otf
```

### 31 模型、62 会话重测

在仓库根目录执行。需要四张空闲的 RTX 4090、CUDA 13.2、Python 3.12 和[清单](code/model-library-31/models.csv)中的全部几何文件。默认从 `/tmp/ch3` 读取 `cells.bin` 和 `dgm/cells.bin`，从 `runs/region-library-31` 读取其余 29 个同名二进制文件。可用 `--dutch` 和 `--library` 指定其他位置。程序逐个检查 SHA-256，统一使用[已保存的 P1 校准记录](code/model-library-31/实测/calibration/)。

```bash
mkdir -p runs
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -Xcompiler=-ffp-contract=off -Ich3/src/renderer -Ich3/src/clipping ch4/code/model-library-31/rolling.cu -o runs/ch4-rolling
python3 -B ch4/code/model-library-31/rolling.py runs/repeat-fixed --layout fixed --first-seed 41001 --seeds 3
python3 -B ch4/code/model-library-31/rolling.py runs/repeat-balanced --layout balanced --first-seed 41001 --seeds 3
python3 -B ch4/code/model-library-31/rolling.py runs/repeat-confirm --layout balanced --first-seed 72001 --seeds 60 --steps 3600 --modes sync75 --policies rolling
python3 -B ch4/code/model-library-31/rolling.py runs/repeat-paired --layout balanced --first-seed 83001 --seeds 20 --steps 180 --policies immediate rolling
```

每次重测指定新目录。为保证各条件可配对，四张卡一次只跑一项。每个完成的实验块在输出目录保留一份编号 ZIP，含四卡逐帧和逐周期日志，摘要写入 `blocks.csv`。复算只使用 CPU，读取编号 ZIP，首次写出 `summary.csv` 与 `users.csv`，再次执行会逐项核对。运行中的目录可用 `--partial` 只读检查已完成的实验块。

```bash
python3 -B ch4/code/model-library-31/verify_rolling.py runs/repeat-fixed
python3 -B ch4/code/model-library-31/verify_rolling.py runs/repeat-balanced
python3 -B ch4/code/model-library-31/verify_rolling.py runs/repeat-confirm
python3 -B ch4/code/model-library-31/verify_rolling.py runs/repeat-paired
```

长序列遇到进程中断时，保留原目录，依据 `blocks.csv` 中最后一个完整记录，从下一种子另开目录运行到原定终点。每个种子都从头回放。合并命令要求完整的连续种子列表，检查程序、输入、校准、绑定和逐像素核验清单一致，并在新目录保留原始 ZIP、来源目录名和原编号。示例中第一批已完成 72001–72003。

```bash
python3 -B ch4/code/model-library-31/rolling.py runs/continuation --layout balanced --first-seed 72004 --seeds 57 --steps 3600 --modes sync75 --policies rolling
python3 -B ch4/code/model-library-31/verify_rolling.py runs/joined --parts runs/repeat-confirm runs/continuation
```

本次测量的两个短测目录为 `runs/rolling-fixed-dev`、`runs/rolling-balanced-dev`，长测两个来源目录为 `runs/rolling-confirm75` 和 `runs/rolling-confirm75-72004`，合并后为 `runs/rolling-confirm75-complete`。配对复测目录为 `runs/rolling-paired-20270101`。P1 校准来自 `runs/multimodel-31-62-online6-20261231`。在每批完成逐帧复算后，使用 `rolling_report.py --case 名称 --export 目录` 保存记录，名称依次为 `fixed`、`balanced`、`confirm75`、`paired`。已有文件内容不同时导出程序会停止。

62 会话长测结束后，修正了独立的 31 用户放置函数，并在该程序中记录余量。62 会话驱动中也将配置字典改为字面量写法。两份测量时的原始程序以 gzip 保存，复核时按[版本表](code/model-library-31/实测/20261231/versions.csv)分别比对原程序与当前程序。62 会话实验使用 `experiment_sessions.py` 中的分配方法。配对复测使用更正后的驱动，CUDA 可执行文件与原三轮短测相同。

### 31 模型、31 会话的补充对照

每个模型只有一个用户，可在两份几何副本之间选卡。[12 ms 余量批次](code/model-library-31/实测/placement31/)和[6 ms 余量批次](code/model-library-31/实测/placement31-6/)包含逐帧原件。CPU 复算从最终分卡结果重新计算每张卡的周期负载。重测时使用与 62 会话相同的模型目录，目录中还需有对应的 `models.csv`。

```bash
mkdir -p runs
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -Xcompiler=-ffp-contract=off -Ich3/src/renderer -Ich3/src/clipping ch4/code/model-library-31/library.cu -o runs/ch4-replica
for margin in 12 6
do
  run_dir="runs/repeat-placement31-$margin"
  FEASIBLE_MARGIN="$margin" python3 -B ch4/code/model-library-31/experiment.py runs/ch4-replica /tmp/ch3 runs/region-library-31 "$run_dir" --policies count_key,count_table,feasible
  FEASIBLE_MARGIN="$margin" python3 -B ch4/code/model-library-31/verify.py "$run_dir" --policies count_key,count_table,feasible
done
```
