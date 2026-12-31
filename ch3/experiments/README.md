# 第三章实验入口

所有命令从 `ch3/` 目录执行（或在仓库根目录使用 `bash ch3/experiments/...`）。只复算论文结果时使用 `make reproduce`，无需获取模型或运行 GPU。

## 第三章补充实验

按[补充验证方案](../docs/protocols/第三章补充验证方案.md)开展新测量时，使用 [supplement.py](supplement.py)。`make check-supplement` 在临时目录验证链表、轨迹、计数和统计，`make supplement-pack` 生成 `build/ch3-four-gpu.tar.gz` 及校验文件。上机包包含[四卡上机说明](四卡上机.md)、原始源码子集、[独立补丁](../src/supplement/integration.patch)、模型导出脚本和必要的历史输入与审计记录。原始网格和 GPU 二进制文件由目标机器提供或生成。

## 输入和源码

```bash
python3 -B experiments/validation.py check
work=$(mktemp -d)
python3 -B experiments/validation.py prepare "$work/prepared"
```

`check` 复算输入设计、核对旧视角排除规则，编译轨迹阅读器并执行合成选择测试。`prepare` 在新目录内重建下列文件。它不会启动 CUDA，也不复制任何正式计时块和留出预测。

| 子目录 | 内容 |
|---|---|
| `source/` | 正式运行时的编译目录、路径和依赖。以[源码包对照表](source_index.csv)逐项核验 |
| `diagnostics/` | 生成 C01–C05 正确性对照所用的独立源码与输入 |
| `run/design/` | 相机、轨迹、轮换顺序和条件表。E1 复用已冻结的 FP32 阈值 |
| `run/pilot/` | 历史机时预算的输入，供冻结程序计算预计用时 |

工作树中，[光栅化与合成](../src/renderer/)和[裁剪算法](../src/clipping/)与正式实验的对应源码逐字节一致。`cag_run.py`、`cag_checks.sh` 和 `plan_inputs.py` 中的原始相对路径属于测量时的目录结构。使用 [validation.py](validation.py) 统一准备编译树。原始清单中保存的路径与当前仓库路径由 [snapshot.py](snapshot.py) 核对。

## 重新测量

模型和硬件条件见[复现说明](../docs/复现说明.md)。完整重测在一个**不存在的新路径**下创建独立的源码、诊断和结果目录。四卡运行前应确保设备空闲，实际耗时随平台变化。

```bash
work=$(mktemp -d)
bash experiments/models.sh "$work/models" /path/to/REGIS.nc /path/to/DGM.nc
python3 -B experiments/validation.py measure \
  --models "$work/models" --rasters /path/to/geomol-archives \
  --out "$work/new-validation"
```

`measure` 先重建输入，再运行独立诊断并冻结设计。E2 与 E4_E2 结束后重新拟合和锁定预测，再导出 G1、G2，采集 E3、E4_E3、E5、E4_E5 与 E1。正式测量在 `new-validation/run/` 下。复测不替换论文数据。重测时使用的本机编译产物与正式归档的二进制哈希可能不同。

## 基线实验

```bash
python3 -B analysis/baselines/major_archive.py --batch m4 --restore "$work/m4-source"
bash experiments/baseline.sh m4 "$work/models" "$work/m4-result"
```

第一条命令只校验及提取源文件。第二条在临时目录中按该批次自己的启动器编译和实测。所有基线均使用独立输出目录，详见[批次清单](../docs/实验版本清单.md)。
