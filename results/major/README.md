# 多 GPU 增量可见性维护实验

[论文与第三章](../../docs/第三章小论文/README.md) · [复现步骤](../../docs/第三章小论文/复现说明.md) · [版本清单](../../docs/第三章小论文/实验版本清单.md) · [记录索引](manifest.csv)

## 目录

| 目录 | 读取方式 |
|---|---|
| [history](history/) | 两个历史快照、恢复前后的 SHA-256、方法标志和主表复算。原数据位于 [coord](../coord/) 和 [revision](../revision/) |
| [replay](replay/) | 从历史快照恢复的独立复跑，以及非空边界测试的重复核验。仅用于一致性比较 |
| 以批次命名的目录 | 原始帧、轮间回放、逐卡审计、阶段诊断、源码快照与封存清单。用批次名匹配索引 |
| [derived](derived/) | CPU 复算结果。各批次下的 summary 为逐条件中位数，pairs 为配对分布，differences 为逐轮差。独立调度器和合成测试另有格式 |
| [状态模型](derived/state/) | 候选和工作量、训练系数、原四方法预测与评分。六方法见 [height](derived/height/) 和 [unseen](derived/unseen/) |
| [去重统计](derived/inputs.csv) | 输入序列、状态对、正式及诊断记录、可追溯逐卡审计。original 是 coord，historical 是 revision，combined 仅合并 revision 与大修，all_records 再纳入 coord |
| [预热回归](derived/reset_regression.csv) | 同一输入下修复前后各 1,944 个首帧计数。见[异常原值](derived/reset_exceptions.csv)和[历史复跑差异](replay/first_frame.csv) |
| [瑞士复核](derived/geoseq/) | 按原顺序回放六条轨迹，另有[单轨迹复核](derived/georepeat/)。各 30 轮，分表归约 |

历史复跑仅有四个首帧辅助变化数与相应旧记录不同。附录 S 给出诊断数组的同步修复及影响范围。原始批次和当前源码均按各自版本保存。

## 只读校验

在仓库根目录，安装 `requirements-major.txt` 后执行。下列命令不更改已发布的 CSV。CPU 复算使用新目录，命令结束显示其路径。

```bash
bash scripts/major_recompute.sh
python3 src/reset/major_plans.py
```

`manifest.csv` 的每一行标明记录类型。history-record 只保存原始证据。history-recovered 对应已恢复的程序。validation-only 属于复跑核验。gpu-run 包含新增实验及其配套的预测、审计和诊断。每个文件的哈希针对磁盘字节计算，包括压缩格式。检查本次测量的逐帧结果时使用对应批次的 `sources.tar.gz`，不以当前工作区替代历史版本。请勿将多批次相同名称的方法合并统计。
