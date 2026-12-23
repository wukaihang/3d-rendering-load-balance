# 云渲染论文选题的反例与复核材料

本目录含三项独立检查。`joint` 检查渲染、编码、传输的联合优化。`placement.py` 穷举第四章的分配反例。根目录的 `probe.cu` 是固定视角显隐的附加检查。三者不共享性能结论。新测使用单张 RTX 4090。四卡 M00 为过去的独立预实验。

## 从已归档结果复算

在本目录运行，Python 3 标准库即可复核表中汇总及穷举。

```bash
set -eu
out=$(mktemp -d)
python3 joint/report.py joint/results > "$out/tables.txt"
cmp "$out/tables.txt" joint/results/tables.txt
python3 placement.py > "$out/placement.csv"
cmp "$out/placement.csv" placement.csv
python3 summary.py frames.csv > "$out/summary.csv"
cmp "$out/summary.csv" summary.csv
```

使用 NumPy 2.2.6 可从逐帧字节、编码时间和误差矩阵重新做排队回放，约需一分钟。所有方案按独立解码的 30 个输入时隙分段，段首 IDR，从已经显示第 0 张真值的状态开始。网络为双向各 6 ms 传播加下行限速，无丢包，视为连续服务。每 500 ms 可以改变带宽。恒定 2、8、25、80 Mbps，或 25/2/2/25 与 2/25/25/2 Mbps。处理时间用对应模型、轨迹、模式的编码和解码中位数平滑，渲染按逐帧 CUDA 事件。缓冲可重叠，单个阶段按顺序执行。联机预测无法访问未来、真实图像或完整码率表。

```bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
cp joint/results/{*.npz,codec.csv,render.csv,repair.csv} "$out"
for step in replay delivery ablate; do python3 "joint/$step.py" "$out"; done
for file in oracle delivery ablation; do cmp "$out/$file.csv" "joint/results/$file.csv"; done
python3 joint/wait_sensitivity.py "$out" > "$out/waits.csv"
cmp "$out/waits.csv" joint/results/waits.csv
python3 joint/report.py joint/results --waits | tail -7
```

## 额外等待与显示节奏

`joint/wait_sensitivity.py` 在 `ablate.py` 的基础上改变请求进入渲染前的固定偏移，每个条件为 0、4、8、12、16 ms 五档等权。偏移不占用 GPU，不能推断真实系统排队分布。固定修复准备 5 ms。额外比较传输完毕后呈现最新可用版本与为每帧保留最后一个可用时隙两种规则。后者故意延后部分本可更早显示的帧，适合检验按期评价的局限。脚本同时验证零偏移、零相位、最新帧规则与原联合枚举一致。

`results/waits.csv` 有 3,456 行。每行对应一个模型、轨迹、链路、期限、修复规则、呈现方式及相位。四种相位分别为 0、1/4、1/2、3/4 个 60 Hz 刷新周期。`shared_plan_error_pct` 为一条四段路径在五档等待下的最低平均失败比例。`conditional_error_pct` 对每个等待档单独取最优后求平均。`loss_pp` 为两者相差的百分点，未对相位和条件加权。期限栏 33 为 1000/30 ms 的简写。`report.py` 加上 `--waits` 时输出四相位汇总。先前的 `tables.txt` 仅对应原始实验。

## 原始实验

在仓库或复现包根目录执行。需要 Python 3.12、NumPy 2.2.6、PyAV 16.0.1（含 libx264 和 libx264rgb）、CUDA 13.2、g++ 11.4、zlib 1.2.13、单卡 sm_89，临时盘约 18 GB。原始表面请遵循 [RING](https://www.ring-team.org/data) 与 [swisstopo](https://www.swisstopo.admin.ch/en/swissjura3d-en) 使用条件。可直接使用已有数据目录。中间 RGBA、配对图和视频未打包。原始时间会随机器负载、编译环境变化。输出在临时目录，脚本不覆盖归档。

```bash
set -eu
data=$(mktemp -d)
python3 deploy/rtx4090/prepare.py R1 --data "$data"
python3 deploy/rtx4090/prepare.py R2 --data "$data"
here=outputs/geo-cloud-review-20261223
bash "$here/joint/run.sh" "$data"
bash "$here/run.sh" "$data"
```

## 文件与实验边界

- `joint/render_views.cu` 编译仓库的现有光栅器。输出 R1 和 R2 各六条 120 帧脚本，两个分辨率，计入 clear/draw/shade，未计回读、网络、浏览器、封盖或拾取。W1、W2、W5、W6 取原始前 120 状态，未重设相邻帧差。Motion 在 W6 显隐基础上连续转向、缩放、剖切，第 60 帧跳转，第 90 帧起停止。Relief 同运动另加逐面漫反射。后两者使用相同运动，不是独立样本。
- `codec.py` 生成 `render.csv` 之外的 `codec.csv` 与 12 份压缩误差矩阵。编解码含 PyAV 像素转换和缩放，四个实验进程并行，各 x264 设 2 线程，解码单线程。ultrafast、zerolatency、不用 B 帧。首轮实验的 CPU 时间受并发影响，不得外推 NVENC。每个 8×8 格固定抽一个像素，32,400 点，矩阵元素为每通道 RGB 均方差。`stale` 是两张无损参考的差，其他键为参考与解码帧的差。另做全图逐字节 XOR 对照，不进入视频枚举。
- `replay.py` 枚举宽度 960/1920、CRF 23/37 和 30/60 Hz 的 8⁴ 种序列，按 60 Hz 取当前已完成解码的最新帧。`oracle.csv` 分列整图真实对齐、全程固定、同帧失真加旧帧失真、单看同帧失真和只看帧龄。`age_cap` 同时约束 P95 帧龄与排空超时，0 表示不加约束。`codec_scale=0.25` 是假设加速的敏感性计算。
- `effect.py` 对每帧分别撤销相机（含缩放）、裁剪平面或整个显隐掩码本次变化，其余分量保持当前。多种变化可重叠。每次非空配对定义一个操作分量事件。`effects.csv` 中 `points` 是配对 RGB 不同的像素数，`wrong` 是解码 RGB 离当前真值不比离撤销状态更近的数量，含平局。事件多数指 2×wrong > points，非感知阈值。`sample_mse` 仅为抽样全图误差。对照配对计算使用全部变化像素。
- `repair.csv` 对当前操作支持区域相交的 16×16 图块编码独立 RGB 无损包，zlib 1，4 字节索引和长度，按收益/字节从高到低选，过大则跳过。可用 512 或 2,048 字节。所有规则都获得相同的操作区域。`mse` 为重建误差，`norm` 除以变化能量，`bound` 为四倍误差不小于变化能量，`angle` 为各向同性误差模型，`previous` 只用前一张完整真值当对照，`margin` 用撤销操作的真值。每个图块同时修复所有分量。保存率分母为原有失败像素与分量对，非全屏。使用全信息排序的结果只反映方法空间。
- `delivery.py` 与 `ablate.py` 限定 60 Hz，比较 4⁴ 种分辨率与 CRF 序列。首个呈现时刻超出期限或该版被更新帧覆盖，所有对应分量像素算失败。末尾允许排空。仅用不推迟下一视频帧的空余链路发送修复包，要求它在该版首次显示前送达。每帧事后选不发、512 或 2,048 字节方案中已知修复数最多的一个。编码结束至修复可发送的额外等待假设为 0、5、15 ms，修复解码及合成取零。这不是相同比特总量下的收益。两套独立循环逐项核对 4 条固定档位的结果。`ablation.csv` 的 `both` 同时可调，`static` 全程固定，`width_fixed` 只调 CRF，`crf_fixed` 只调分辨率。
- `envelope.py` 单独比较 1080p60 整条序列的色度、RGB 无损及稀疏覆盖，未接入网络。`envelope.csv` 中 `unique_wrong` 将同像素多分量失败去重，`previous_missed` 表示前帧判据修复后仍残留的去重位置。覆盖流是升序像素位置差和 RGB，以 zlib 1 一次压缩，非空包另计 4 字节记录数。每包校验位置、颜色和无损 RGB 编解码。主码流参考缓冲不被覆盖。`sparse_lossless_B` 为首帧 RGB 全图加每次所有改变像素的精确更新，首帧只计压缩载荷。未标定不同浏览器的色彩转换及 4:4:4 兼容性。
- `placement.py` 为逻辑构造，四张卡每卡三个租户，单请求绘制 2 ms，早期任务需在 4 ms 前完成，普通任务 10 ms，每 10 ms 一轮，同步到达。`placement.csv` 列出全部布局的精确超时计数。不能据此推断真机性能。
- `probe.cu` 单独检验 W2 固定视角和全显锚点的组号推断。新掩码可选组为历史未隐藏获胜组及当时隐藏组的交集，剔除本次隐藏组。若历史胜者当前均被隐藏则回退。直接交集与额外收紧的集合分别检查，所有非重复状态按客户端已知的失效像素顺序发送未知组号或候选索引。两者计数一致。这里不维护三角形和深度精确性。额外收紧不等同完整求解偏序。脚本在临时目录插桩，对照组逐帧检查同源 GPU 首交对应的组号。`pairs_first` 是同一批掩码的重排。
