# 局部可见性维护补测

> **大修版说明**　本文保留早期记录和当时的运行方式。两份历史清单对应的版本现已从归档恢复。复算和重跑请使用[新版入口](../../docs/第三章小论文/复现说明.md)与[版本清单](../../docs/第三章小论文/实验版本清单.md)。旧制图脚本会写入同名图片，若需复查早期图稿请使用独立工作副本。

[修订稿](../../docs/第三章小论文/中文稿.md) · [逐条答复](../../docs/第三章小论文/审稿回复.md)

## 复算

从仓库根目录执行，统计和制图无需 CUDA，也无需下载地质模型。先安装根目录 requirements.txt。图表需 Matplotlib，独立阅读版另需 Markdown 和 latex2mathml。统计脚本使用断言，请保留 Python 默认检查。

```bash
bash scripts/coord.sh stats
python3 src/reset/revision_exhaustive.py
python3 src/reset/revision_stats.py
python3 -m pip install matplotlib Markdown latex2mathml
python3 src/reset/revision_figures.py
python3 src/reset/revision_html.py /tmp/paper.html
```

| 问题 | 记录及统计 |
|---|---|
| 原始五组 | ../coord 下 fresh、cross。表 2 配对值见 pairs.csv，事件分位数见 event_latency.csv |
| 同布局消融 | regis、dgm 复用 ../coord 的同名轨迹。matched 每帧重置接收目录及缓存，dense 不查接收目录，sparse 加接收目录，joint 改用编号，final 再加发送目录，copyID 额外复制根卡局部键 |
| 多片元 | dwell 逐卡计数回读，parallel/ 两视角均衡并行计数。按视图重新构建，不缩小已分配池。审计记录 csr_bytes 为该卡到当时的工作区容量，含偏移、游标和 CUB 临时区 |
| 空间与扩展性 | row、layer、two、one 共用 space.txt。per_gpu.csv 给出联合每卡的处理帧均值和累计工作量。scaling.csv 对齐相同序号，卡数之间没有随机交错，单卡 final 为 incV 与 final 共用计算参照 |
| 事件与控制变量 | balance 的六相位结果见 rotations.csv，admissions.csv 由独立完整扫描计数。tiles/ 下 reverse 为反序三视角复核，tiny 为小幅阈值推进，map 为实测图块图，moving 与 cold 的同轨迹尾段见 history.csv |
| 显存与边界 | memory.csv 为各方法独立进程分配差值，仅测绘制工作区。计时程序另分配约 14.93 GB 的 600 帧参考区、诊断缓冲和未用方法的共享空间。edges.txt 和 exhaustive.txt 分属 CUDA 反例与离散穷举 |
| 地质层 | layers.csv 的面积为有效四边形数乘 0.01 平方公里。交并比按平面格网计算，不能解释为屏幕遮挡率 |

每批 `*.csv.gz` 为原始逐帧记录，round 为 −1 时记录 CUDA 阶段事件，0 为工作量和一致性审计，1–5 为正式墙钟测量。逻辑字节含 index、payload、control。阶段合计见 stages.csv，逐帧最长光栅、压紧和两段搬运时间取卡间最大，解码按根卡串行流求和。多个流重叠，不能叠加求总时延。tiles/copy.csv 是独立记录的快照事件。未记录跨设备统一时间轴。

`*.audit.gz` 仅保留实际处理帧。局部状态指标使用 final，incV 与 V 根卡在归并后已覆盖局部键。目录列只在根卡有值。changed 含首帧背景初始化，lost 与 new_winners 仅在更新帧有意义，后者只计进入并胜出的片元。new_clusters 指当前未被剔除且可能受重显或阈值放开影响的簇，混合层保守纳入，overlap 为其投影同时碰到失效块的数量。tile_counts.csv 只对 tiles 计算误标比例。每条 `.wall` 行依次为轨迹、轮次、方法、关闭校验的整段毫秒数。rounds.csv 和 summary.csv 的 sent_ratio 分母为远端总像素机会数，仅 V 或 incV 可直接解释为局部非空率。

## 真机重测

需四张可用显存足够的 sm_89 GPU。下面准备的两个导出文件可在不同批次间复用。输入哈希见 data.sha256，导出哈希位于 sources.sha256 末两行，路径可变。测试环境为 CUDA 13.2、同构 RTX 4090。下列命令使用新临时目录，保留原始记录。

```bash
models=$(mktemp -d)
python3 src/reset/regis.py "$models"
curl -fsSL --retry 3 https://www.dinodata.nl/opendap/DGM/DGM.nc -o "$models/DGM.nc"
echo "53aad2b7216a5aef48899bd6689094110400ee35ae49f2bca4e7d72633cc166e  $models/DGM.nc" | sha256sum -c
mkdir "$models/dgm"
PYTHONPATH=src/reset python3 - "$models" <<'PY'
from pathlib import Path
import sys
from regis import export
root = Path(sys.argv[1])
export(root / "dgm", root / "DGM.nc", 35)
PY
bash scripts/revision_all.sh "$models" "$models/replay"
```

所有重测入口使用当前 src 中的实现。逐卡计数与并行计数由 PARALLEL_LISTS 开关区分。各批 sources.sha256 记录当次实验的源码与路径，供追溯使用。清理后不再保留旧源码快照，因此当前代码的哈希和重测时间可能与原记录不同。统计复算直接读取原始记录，不依赖旧源码。
