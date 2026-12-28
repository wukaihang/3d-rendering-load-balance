# 第三章正式验证复核

先看[实验后的改稿建议](实验后改稿建议.md)和[第三章重点修订](第三章重点修订.md)。修订针对中文稿 5.2、5.5、新增 5.6、学位论文 3.5.2、3.5.5、3.5.6，以及相应的引言、方法、讨论、附录和英文稿。正式实验无需重跑。

**证据边界。** 原六方法只在四卡上预选，维持原 27/32。E3 在相同轨迹上补测，单列八方法的结果。E5 的 72 个条件只有 12 个不同的决策输入。按封存选择，整段命中 34 个，49 个损失不超过 5%。同为新相机，REGIS II 平均损失 0.105%，GeoMol17 的两个窗口合计 8.843%。新结果支持明确已知驻留时的选择边界。未知段长、实际预算下的动态调度和其他硬件仍需独立检验。

## 先看哪一份数据

| 需要查证的问题 | 建议稿表号 | 入口 |
|---|---|---|
| 启用 H 在何时更快 | 3.5.2、Q5–Q7 | [90 个控制条件](数字表/E1_controls.csv)、[216 组短长驻留比较](数字表/E5_bound.csv)、[图 Q1](figures/r3_dwell.png) |
| 补两个方法是否改变原留出 | 3.5.5、O5 | [旧轨迹同批扩展](数字表/E3_extension.csv) |
| 把卡数纳入预选的价值 | 3-23、英文 11 | [六种策略](数字表/E5_scores.csv)、[同轮比较](数字表/E5_pairs.csv) |
| 哪些条件的迁移损失大 | 3-24、英文 12、O6 | [按区域](数字表/E5_regions.csv)、[按相机](数字表/E5_cameras.csv)、[图 O2](figures/r3_loss.png) |
| 整段与慢帧的区别 | 3-25、英文 13 | [同一选择的五份成绩](数字表/E5_primary.csv) |
| 误拒和超限 | 3-26、英文 14、O7 | [28 种预算](数字表/E5_budget.csv)、[七个反例](数字表/E5_exceed_2ms.csv)、[图 O3](figures/r3_budget.png) |
| 倍率与驻留能区分多少情况 | 3.6.2、O8 | [共同选择的样本内最小损失](数字表/E5_information.csv)、[两两配对](数字表/E5_matched.csv) |
| 仅替换模型常驻量能否修正误拒 | 3.6.2、附录 O | [按条件检查所有候选](数字表/E5_memory_screen.csv) |

最后两行是看到数据后的探索。对每一组重新挑选的结果以及模型字节数替换检查均不进入冻结预测。附录 G1、G2 的图表编号与模型名在各自语境中使用。

## 重建建议稿和复核

在项目根目录执行。`make_copy.py` 默认在新的系统临时目录复制文稿并核对[原稿指纹](原稿.sha256)，对副本使用[建议补丁](建议修改.patch)，复制三幅新图，调用已有排版脚本生成派生章节，再按[建议稿指纹](建议稿.sha256)比对。也能从已合入修订的交付包复制并核验。需要 Git、Python 3.12、pandas 3.1.2 和 NumPy 2.3.5。复算不启动 GPU。现有文件夹不会被覆盖。

```bash
f="docs/第三章小论文/正式验证复核"
python3 -B "$f/audit_tables.py"
work=$(mktemp -d)
python3 -B "$f/make_copy.py" --out "$work/review"
python3 -B "$f/results_tables.py" --folder "$work/review/docs/第三章小论文"
```

`audit_tables.py` 只依赖标准库。通过不同于正式评分器的实现，检查 E1 计数、E3 机会成本、4,032 个冻结选择与拒选、全部 560 行覆盖率和 100 行无预算汇总、分组损失、2 ms 超限及模型常驻量诊断。`results_tables.py` 由 CSV 逐个重建 4 张正文表、7 张附表及 4 张英文表的内容，与合入修订后的各版对照。原稿没有这些表。

**完整项目和封存记录。** 以下命令从项目根目录运行，要求 `results/cag2`、历史轨迹、预审输入及原程序可用。项目的历史批次仍按[修订复核](../修订复核/README.md)核对。交付压缩包不包含模型、完整原始回放和 GPU 可执行文件。

```bash
f="docs/第三章小论文/正式验证复核"
python3 -B "$f/verify_run.py" --deep
python3 -B "$f/analyze.py"
```

- `verify_run.py` 先核对 [13 个顶层清单](checks.sha256)及其子清单、开发输入、封存时间与源码。只读 E2 和 E4 的开发数据在临时目录重建预测，逐字节核对五个文件。`--deep` 从原始记录重建全部计时块和资源表。归约沿用冻结的验证逻辑。连续回放只核对末帧，不能算作全部帧通过图像比对。
- `analyze.py` 默认从封存结果重算并比较此处 50 份 CSV。只有显式使用 `--write` 才更新本目录下的数字表。原预测和实验不接受写入。`preflight` 对应[窗口预检表](../预审/留出窗口预检.csv)。G1、G2 的几何文件另对照 `windows/G1/geometry.sha256` 及 `windows/G2/geometry.sha256` 核过，几何大文件不在紧凑表内。
- 旧设计说明首页曾写 `results/cag`。本次只使用 `results/cag2` 的 [设计记录](../../../results/cag2/freeze/design.json)和[预测锁定记录](../../../results/cag2/prediction/locked.json)。本地封存于 2026 年 12 月 28 日 03:23:38 和 05:02:50 UTC，不能替代独立预注册。试跑和历史复测均未并入正式轮次。

**重建图和工作簿。** 图使用 Matplotlib 与支持中文的字体，Excel 使用 XlsxWriter。`work` 可沿用上文临时目录。

```bash
python3 -B "$f/plot_results.py" --font /path/to/sans.otf --out "$work/figures"
python3 -B "$f/workbook.py" "$work/results.xlsx"
```

## 数据字典

以下文件均在[数字表](数字表/)，文件名省略 `.csv`。时间为 ms，设备用量和通信量如无单位后缀按字节，`_GB` 为十进制 GB。`_pct` 已乘以 100，`_pp` 是百分点。工作簿以 Excel 百分数显示。预算中的 0 表示该项不限。空白表示不适用或没有合格选择，例如每帧换视图时没有更新均值。不同输入间不以同一轮号配对。

| 文件 | 用途和口径 |
|---|---|
| `inventory`、`windows` | 正式回放、连续回放、资源进程及最大池容量。窗口坐标从 0 开始，几何编码每个有效四边形 20 字节 |
| `checks_coverage`、`checks_feedback`、`checks_reset`、`checks_occlusion` | 单独的正确性诊断，依次为区间与端点、控制反馈、首帧重置和故意漏传。故障对照不参与速度排序 |
| `locked_same_path`、`locked_training`、`locked_residual15`、`locked_predictions`、`locked_forecast` | 原预测目录的五份逐字节副本。拟合端点为 1 和 180 帧，15 帧只查残差。原始冻结选择含 12 个输入、28 组预算、6 个候选集、2 个规则 |
| `E1_controls`、`E1_paired`、`E1_layers`、`E1_masks` | 90 条轨迹、720 行同轮四法时间、9 个层覆盖分组、60 个同几何显隐对照。逻辑访问合计 179 个更新帧，时间含第 0 帧。`QH` 为 `Q−S`。`upper_hidden_pct` 为新增隐藏无解区间全长除以新增访问 |
| `E3_extension` | 沿用原选择，将八轮内原六法最小值和八法最小值同时列出。正的 `gap_pct` 表示放宽集合有收益 |
| `E3_configs`、`E5_configs` | 每种输入和配置一行。`total` 为逐帧耗时之和的轮间中位数，`wall` 为连续回放中位数，`peak` 为逐轮最大帧中位数。`worst_peak`、`worst_start_max` 取所有轮次最差值 |
| `E3_bound`、`E5_bound` | 同一输入、同一卡数，有无 H 的配对整段差中位数。正值代表加 H 更快。`_start_ms`、`_edits_ms`、`_gap_ms` 用均值作可加分解。`S_Q` 是含视图起始的有序访问节省比例 |
| `E3_phases`、`E5_phases`、`E3_events`、`E5_events` | 阶段、计数及正式事件分布。阶段不可相加代替墙钟。E5 阶段按事件拆分。事件统计包含超过 1、2、5 ms 次数，分位数先逐轮求再取中位数 |
| `E3_resources`、`E5_resources`、`E3_max_pool`、`E5_max_pool` | 三次新进程的设备与分配记录，完整表最大片元槽数及首次达到的帧。`process_gpu` 取设备用量采样，`allocated` 为分配日志。`simultaneous` 和 `sum_of_highs` 分别为同一时点合计峰值、各卡峰值之和 |
| `E5_forecast`、`E5_decisions`、`E5_primary` | 无预算的 12 个选择、每个选择下 6 条轨迹汇总、72 条轨迹按五个目标重评。`S` 是所选配置耗时，`O` 是同一指标最优时间，`loss_pct` 为 `100(S/O−1)` |
| `E5_scores`、`E5_regions`、`E5_cameras` | 分策略、区域、相机统计。`scope=all` 为共同 24 配置基准，`four` 为四卡内部参照。`first` 为严格命中数。`twice` 只计所选值严格超过两倍。`suite_pct` 用总和之比 |
| `E5_pairs`、`E5_error`、`E5_calibration` | 同轮对照减联合预选，正值表示联合预选更快。固定方法或卡数的误差分解依赖次序。预测误差以预测减实测计，另列分项中位数不可加的余项 |
| `E5_coverage`、`E5_budget`、`E5_budget_by_region`、`E5_budget_cases` | 全策略覆盖率、严格联合规则的 28 项汇总、按区域汇总和 2,016 个逐条件判定。`false_reject` 看各策略自身允许的可行项。`overrun` 看实际选择是否超限。只有联合规则的本批结果可直接按四类互斥相加 |
| `E5_exceed_2ms`、`E5_intersections` | 全程 2 ms 的七个反例，以及同一倍率与驻留下六个条件共同可行的配置数。只以逐轮原帧判定是否超限 |
| `E5_loo`、`E5_stability` | 同时删一轮后重算 24 次，另给出条件级损失范围。预选不重新拟合 |
| `E5_groups`、`E5_information`、`E5_matched` | 给定相同输入时的组内最小平均损失和独立最大命中数，以及 108 个大小固定为二的配对。完全细分至每组一条时的零损失只用于自检 |
| `E5_memory_shift`、`E5_memory_screen` | 事后对 1,728 个输入与配置组合替换模型字节数，按三个显存上限检查保留、错删、实测不合格项和可行最优差距。未改动任何封存分数 |
