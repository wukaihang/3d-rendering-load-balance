# 多 GPU 地层裁剪与多租户渲染

| 内容 | 文档 | 实验记录 |
|---|---|---|
| 第三章　面向交互式地层裁剪的多 GPU 增量可见性维护方法 | [论文](docs/第三章小论文/中文稿.md) · [第三章](docs/第三章小论文/第三章.md) · [配套材料](docs/第三章小论文/README.md) · [审稿回复](docs/第三章小论文/审稿回复.md) | [实验索引](results/major/README.md) · [版本清单](docs/第三章小论文/实验版本清单.md) |
| 第四章　数据驻留、请求调度与容量 | [实验结果](docs/第四章/README.md) · [复算说明](docs/第四章/复算.md) | [多租户实验及借卡回放](results/reset/) |

## 复算与检查

在仓库根目录执行。复算使用保存的测量记录，无需显卡或原始模型。构造器和 CPU 反例需要支持 C++17 的 g++。

第三章大修版包含两批历史补测及新增实验，统一入口核验封存文件并在新目录中复算。

```bash
python3 -m pip install -r requirements-major.txt
bash scripts/major_recompute.sh
python3 src/reset/major_plans.py
```

原有分项检查与第四章复算仍可单独执行。

```bash
python3 -m pip install -r requirements.txt
bash scripts/check_cpu.sh
bash scripts/coord.sh stats
python3 src/reset/revision_exhaustive.py
python3 src/reset/revision_stats.py
bash scripts/reset.sh stats
```

## 真机重测

- 第三章大修版按[复现说明](docs/第三章小论文/复现说明.md)准备对应模型，使用 `scripts/major_rerun.sh` 从各批冻结快照重测。旧入口 `scripts/coord.sh` 和 `scripts/revision_all.sh` 使用工作树源码。
- 第四章使用 `bash scripts/reset.sh measure`。全量输入需要约 111 GB 锁页主存，详见[环境与资源要求](docs/第四章/复算.md)。
- 数据来源见 [REGIS II](data/REGIS/README.md)、[Rockies](data/Rockies/README.md)、[Plains](data/Plains/README.md) 和 [Midwest](data/Midwest/README.md)。
