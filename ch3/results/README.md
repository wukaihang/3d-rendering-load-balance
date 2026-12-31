# 实验记录与论文表格

[工作簿](results.xlsx)汇集正式验证中的 72 个条件、28 组预算和 1,728 个候选配置等数据。按论文表号查阅[实验版本清单](../docs/实验版本清单.md)，按字段查阅[正式验证](../docs/正式验证.md)和[对照实验](../docs/对照实验.md)。

## 正式验证

`validation/` 仅收录完整跑完且通过封存核对的批次。E1、E2、E3、E5 的 205 个计时块合计 56,192 次回放和 10,114,560 个正式计时帧。E4 的独立资源进程另行计数。表格和计数含义可从[清单](tables/validation/inventory.csv)和[实验设计](validation/design/blocks.csv)核对。

| 记录 | 数量 | 论文用途 |
|---|---:|---|
| [E1](validation/E1/) | 90 个块，2,880 轮 | 裁剪方向、阈值与显隐的控制实验 |
| [E2](validation/E2/) | 11 个块，9,792 轮 | 开发集 17 条输入，卡数与方法交叉比较、端点校准 |
| [E3](validation/E3/) | 32 个块，2,048 轮 | 同一批旧轨迹扩展到四卡八方法 |
| [E4_E2](validation/E4_E2/) · [E4_E3](validation/E4_E3/) · [E4_E5](validation/E4_E5/) | 1,512、768、5,184 个进程 | 按需分配、设备占用和容量历史 |
| [E5](validation/E5/) | 72 个块，41,472 轮 | 新相机与新窗口，检验已冻结的预选规则 |

[预测锁定](validation/prediction/locked.json)在[新窗口](validation/windows/)导出和 E3、E5 正式测量之前完成。[正确性诊断](validation/checks/)与[机时预估](validation/pilot/)是[冻结设计](validation/freeze/design.json)明确依赖的先行记录，均不作为正式速度样本。`tables/validation/locked_*.csv` 是预测原件的逐字节副本，供单独核对紧凑表。

## 基线与诊断

| 路径 | 保留原因 |
|---|---|
| [baselines/coord](baselines/coord/) | 原五轮、交互轨迹及开发对照，支撑附录 A、C、F 和覆盖计数 |
| [baselines/revision](baselines/revision/) | 分区、卡数、缓存与历史轨迹，包含图 1 的归档参考缓冲和图块诊断 |
| [baselines/major](baselines/major/) | 正文消融、留出、分辨率、跨模型和正确性对照。含[逐文件索引](baselines/major/manifest.csv)、[归约结果](baselines/major/derived/)与[首帧回归](baselines/major/derived/reset_regression.csv) |
| [tables/diagnostics](tables/diagnostics/) | 从上述记录和 E2 重建的 30 份表及独立分区核对表 |
| [tables/validation](tables/validation/) | 正式验证的 50 份数值表，包括预算与内存反例 |

原四卡六方法预测和 E5 的联合预选采用不同输入、候选集和测量条件。历史复跑只检验一致性，各批时间分别统计。

## 核验与恢复

在 `ch3/` 目录运行 `make check` 或 `make reproduce`。前者核对[13 个清单摘要](validation/SHA256SUMS)、归档成员、预测和论文表格，后者增加逐帧复算。

29 份源码包在采集时自动收录了与本章无关的程序。发布目录的 `sources.ch3.tar.gz` 保留本章所需成员。原始 `sources.sha256` 和 `checksums.sha256` 继续指向采集时的文件与哈希。[源码包对照表](../experiments/source_index.csv)记录每份原包、现包及成员清单摘要。检查器逐项核对原清单内的保留文件，并单独验证 `reset` 引用的嵌套包。仅凭旧目录的 `sha256sum -c` 不能检查重组后的文件树。

`make verify-history` 额外从 Git 本地对象库读取提交 `a4af400`，按字节比对 29 份原包和发布包中的所有保留成员。该命令还会比对 6,053 份直接迁移文件的原始 Git 对象，不会切换分支或改动工作区。其他复算不依赖旧提交。
