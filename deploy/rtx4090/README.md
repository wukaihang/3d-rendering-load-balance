# 四张 RTX 4090 的云渲染容量预实验与历史回放

## V4　重跑 M00

在仓库 `deploy/rtx4090` 或解压后的服务器包根目录执行。需要四张空闲 RTX 4090、CUDA 13.2、Python 3 和足够主存。生成的 56 GiB 高程仅驻留在主存和各卡分片中，建议至少 64 GiB 空闲主存。两卡组每卡使用 23 GiB 几何，另有 CUDA 上下文和图像缓冲，本机运行后剩余仅约 110 MiB。请先核对空闲量。数据按公式生成，不依赖 R1、R2。程序只在 127.0.0.1 建立临时 TCP 连接，结束即关闭。

```bash
set -e
nvidia-smi
free -h
out=$(mktemp -d)
bash cloud/run.sh "$out/pair"
bash cloud/run.sh "$out/three" --three
python3 cloud/audit.py "$out/pair" "$out/stats" --three "$out/three"
cat "$out/stats/rounds.csv"
```

第一条回放比较两卡和四卡，第二条为独立的三卡补测。每次传入未创建的输出目录。每组输出运行日志、校验摘要、逐请求时钟。复核无须 GPU，可直接读归档的 requests.csv.gz。查看 rounds.csv 中的 pass_tenants、worst_p95_ms、gpu_equiv 与 upload_GiB，再回查 tenants.csv。M00 只校准固定分片的容量边界。新两章的正式实验按 V4 方案执行。

## V3　单会话实验复现

本方案固定用于单节点四张 NVIDIA GeForce RTX 4090（计算能力 8.9，`sm_89`）。包内用同一套 CUDA C++ 绘制代码比较一、二、四卡。输入为真实地层面和断层面，输出为分组着色的不透明图像，支持固定正交投影、按组显隐和半空间剖切。采用单进程多设备、离屏计算与主卡合成。启动路径不依赖 X11、EGL、MPI、PyTorch 或桌面。程序只在前台运行，不租用、续租或关闭机器。

先按第 1 节验证硬件，再按第 6 节复现旧版两章。第 5 节说明如何生成 geo-rtx4090.tar.gz，仓库不保存该压缩包。包中 theory.md、protocol.md、baselines.md、tracker.md 以 V4 为准，V3 原协议附在文末。matrix.xlsx、runs.csv 和 review.pdf 保留 V3 口径。R1 原包随附，R2 需另取。

## 1　建议先跑通最小闭环

实验设备固定为本机同节点 4 张 RTX 4090。工具链为 Ubuntu 22.04、CUDA Toolkit 13.2 **devel**（nvcc V13.2.51）、g++ 11、Python 3.12；编译目标为 sm_89，脚本默认 `ARCH=sm_89`。本机实测四卡经 PCIe Host Bridge（PHB）互联、无 NVLink，传输路径为锁页主存中转（`host staged`）。以实际 nvcc 的目标列表和试运行为准。

驱动为 595.80，nvidia-smi 显示的 CUDA Version 反映驱动支持能力，实际编译器用 nvcc --version 查看。先确认是同一节点四张卡，建议至少 8 GB 可用主存，实验目录预留 5 GB 以上，批量存图需要更多。平台若提供持久盘，把解压目录放在持久盘中。

### 从 Mac 上传

在本项目根目录运行。把平台提供的 SSH 地址和端口填入环境变量。若平台发的是 `ssh -p 12345 user@host`，则 GPU_HOST 只填 `user@host`。密钥选项可放到本机 SSH 配置中。

```bash
export GPU_HOST='user@host'
export GPU_PORT='12345'
scp -P "$GPU_PORT" outputs/rtx4090-pilot/geo-rtx4090.tar.gz "$GPU_HOST:~/"
ssh -p "$GPU_PORT" "$GPU_HOST"
```

### 服务器已有 CUDA 开发环境

首次解压到新目录，避免覆盖已有试验。以下按 Bash 执行。进入结果目录前先记下该次输出的 OUTPUT 路径。

```bash
mkdir -p "$HOME/geo-jobs"
job=$(mktemp -d "$HOME/geo-jobs/pilot.XXXXXX")
tar -xzf "$HOME/geo-rtx4090.tar.gz" -C "$job"
cd "$job/geo-rtx4090"
sha256sum -c SHA256SUMS
nvidia-smi -L
nvidia-smi topo -m
nvcc --version
nvcc --list-gpu-code | grep -Fx sm_89
python3 -V
g++ --version
python3 verify_v3.py &&
bash run.sh probe &&
bash run.sh check R1 W5 8 &&
bash run.sh time R1 W5 60
```

已由平台限制为四张可见卡时，沿用当前环境变量。分配超过四卡时，在有权使用的卡中选择四张，例如 `export CUDA_VISIBLE_DEVICES=0,1,2,3`。程序内部 0 号是该列表首卡。Slurm 等平台使用调度器给定的可见卡序，勿自行扩大。探针打印 PCI 总线号，便于与拓扑对应。

### 服务器是允许运行 Docker 的宿主机

宿主机须已经有容器 GPU 支持，参见 [NVIDIA 的容器测试](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html)。在已经分配好的云容器里优先用上一条路径。下列 Docker 示例假定一台仅分配给该任务的四卡节点，四张均可用。镜像构建需要访问镜像源和 Ubuntu 软件仓库。

```bash
docker build -t geo-rtx4090:cu132 .
docker run --rm --gpus all -u "$(id -u):$(id -g)" -v "$PWD:/work" \
  geo-rtx4090:cu132 bash -c 'bash run.sh probe && bash run.sh check R1 W5 8 && bash run.sh time R1 W5 60'
```

若实例只给 runtime 镜像，优先使用 CUDA 13.2 devel 模板，或让现有 13.2 工具链进入 PATH。避免在租赁容器内重装宿主驱动。没有 nvcc 时仍可执行 `bash run.sh cpu R1 W5 3` 验证数据和文件路径。

## 2　先读哪些结果

| 输出 | 读法 |
|---|---|
| system.txt、log.txt | 查看 GPU 型号、驱动、编译器、拓扑、逻辑卡号、传输路径、建表和装载时间。 |
| links.csv | 1、2、3 分别是单路回主卡，123 为三路并发。每路 1 MB、8 MB、24,883,200 B。20 次预热、100 次测量。报告聚合有效带宽与主机计时 P50、P95。|
| summary.txt、各法 CSV | check 的多卡 wrong_pixels 必须全为 0。单卡是本次参考，记 NA。time 统计绘制提交到主卡成图的耗时，含跨卡回传、同步和图像合成。 |
| 各法 PPM | 各自第一帧。可以拉回 Mac 对照。若首帧为空或有任一不同像素，程序以非零码退出。 |

探针要求四张卡，逐对查询 P2P，实测三张从卡到主卡。若不能启用直连则使用锁页主存中转。用 `TRANSPORT=host bash run.sh probe` 强制中转，再以同一开关测试渲染。P2P enabled 是设备能力与启用结果，实际传输路径需结合拓扑和测量判断。主机中转的链路字节数通常大于逻辑载荷。参见 [NVIDIA 多 GPU 指南](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html)。

## 3　可执行的对照

| 名称 | 执行方式 | 1080p 每帧计划远卡有效载荷 |
|---|---|---:|
| single | 一卡完整图，作为参考 | 0 B |
| dual | 两卡分组内轮转，整图回传 | 24,883,200 B |
| data4 | 四卡分组内轮转，整图回传 | 74,649,600 B |
| island22 | 上下两个屏幕区域，各两卡分几何，三张从卡各回半幅 | 37,324,800 B |
| screen4 | 四卡各负责水平四分之一，遍历全部几何 | 18,662,400 B |
| km1 | 四卡按 Mt-KaHyPar 的单约束连通度划分，整图回传 | 74,649,600 B |

RGBA8、正浮点深度 32 位与图元 ID 32 位共 12 B/像素。每张卡完整驻留几何，主卡也绘制。图元按组内 Morton 排序后分成至多 1,024 面的簇。深度与 ID 合成 64 位键，采用局部原子最小值和主卡逐像素最小值。二维分带使用半开整数行区间。当前实现全部从卡直接把负责区间发回主卡，岛内不额外做局部归并。2×2 是岛式并行的本地适配。所有方法使用同一个逐三角形 CUDA 软件光栅器。它适合隔离布局效果，不能代表硬件图形流水线的极限性能。

**计时边界**　run.sh 的布局实验先做 3 帧预热。time 不含文件解析、静态分区、索引上传、相机表预计算、首次编译、PPM 落盘及屏幕显示。check 另起一个单卡参考执行器，逐帧完整读回核对深度、ID、RGBA。单卡校验共享同一光栅规则，可发现分配与合成错误。独立几何精度检验和正式交互端到端测量仍需补做。CPU 模拟只用于正确性验收。

## 4　放大到第二套数据

```bash
python3 prepare.py R2
bash run.sh check R2 W5 8
bash run.sh time R2 W5 60
VARIANTS="data4 island22 screen4" bash run.sh check R1 W2 24
ZOOM=2 VARIANTS="data4 island22 screen4" bash run.sh check R1 W5 8
VARIANTS="single data4 island22 screen4" bash run.sh time R1 W1 60
```

可选 W1 连续收缩、W2 显隐、W5 混合轨迹、W6 往返恢复、W7 切换压力，最多 600 帧。W5 前 60 帧只覆盖第一段，完整转向与更多法向请跑 600 帧。其他分辨率可设置 WIDTH、HEIGHT。固定 W5、1920×1080 时自动加载随包分区，换轨迹或分辨率时需要重新建图并显式传入 PART，默认跳过 km1。R1 原包随包提供，离线可用。R2 可在本地下载官方 ZIP 后上传，执行 `python3 prepare.py R2 --zip /path/to/official.zip`。prepare.py 按固定版本校验 SHA-256。遇到版本变化，保留旧分组映射并先核查新对象顺序。

若需重新生成超图分区，先在 CPU 上创建图，再读图进行单约束 KM1 划分。可在有网的本机完成。预制分区的算法参数为 mtkahypar 1.7.1，确定性预设，4 线程，种子 11，容差 5%。超边来自首帧 32×32 图块上的簇投影包围盒，顶点权重为面数。忽略只有一个簇的超边。按初始视角建一次，整段冻结。每次更改数据、簇规则、视角或分辨率都要重新生成对应分区。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install 'mtkahypar==1.7.1'
bash run.sh graph R1 W1 1
# 替换为本次 graph 命令输出的具体目录
graphdir=results/REPLACE_WITH_GRAPH_RUN
.venv/bin/python partition.py "$graphdir/tiles.hgr" "$graphdir/owners.part"
PART="$graphdir/owners.part" VARIANTS="data4 km1" bash run.sh check R1 W1 30
```

ZOOM=2 表示以图像中心放大两倍。改变缩放后，建图和渲染都要传相同的 ZOOM 值，程序会自动停用默认分区。自备分区必须按相同簇顺序每行写一个 0 到 3 的卡号。命令只检查长度和卡号，需人工对应数据与轨迹版本。普通 KM1 预设与 ESA 2026 多约束分支分开记录。正式对比另记录建图、重平衡、候选更新的总成本。

## 5　归档与复现

服务器在解压后的 geo-rtx4090 目录运行 `tar -czf "$HOME/geo-results.tgz" results`。在 Mac 项目根目录运行 `scp -P "$GPU_PORT" "$GPU_HOST:~/geo-results.tgz" ./`。保存原始日志后按租赁平台规则关机。多个试次使用独立输出目录，避免覆盖。需要从源码重新打包时，在项目根目录运行 `python3 deploy/rtx4090/package.py`。它只打包列出的文件，自动下载并校验 R1，也可加 `--r1-zip` 指定本地原包。

[源数据 R1](https://www.ring-team.org/data) 按提供者许可随包附原始 ZIP。引用 Collon P, Steckiewicz-Laurent W, Pellerin J, Laurent G, Caumon G, Reichart G, Vaute L. 3D geomodelling combining implicit surfaces and Voronoi-based remeshing: A case study in the Lorraine Coal Basin (France). Computers & Geosciences, 2015, 77, 29–43.

[源数据 R2](https://www.swisstopo.admin.ch/en/swissjura3d-en) 来自瑞士联邦地形局 swisstopo，swissJURA3D MA1，GOCAD 2026-03-18 版。原模型通过官方链接另取。两套模型都以官方包及固定对象编号为准。

## 6　验证 V3 第三章和第四章

下面在解压后的 geo-rtx4090 目录运行。验机命令和传输方式见第 1、2 节。按顺序执行，前项失败就先保留结果与设备日志。

```bash
bash research.sh switch R1 W7 60 time &&
bash research.sh cache R1 W1 30 check &&
bash research.sh cache R1 W6 60 check &&
bash research.sh cache R1 W6 60 time
```

- **第三章**　switch 先为 W8 的四种布局各预热一次，再对 128 个转移各测 5 次。每次先运行前布局再计时新布局。pair_times.csv 保存标定值。model.json 保存 ρ、暂态项和见证。check_online.csv 的 wrong_pixels 应全部为 0。time_online.csv 保存实际服务时间。comparison.csv 并列实测 P95 和模型差值。单次命令按 fit、check、time 运行。四个执行器同时驻留，fixed0 只在主卡服务，显存占用与 run.sh 的独立单卡不同。
- **独立求解**　把 switch 打印的 OUTPUT 目录传给 `python3 separate.py 结果目录 --seconds 60`。批量入口要使用 OUTPUT 下具体的 R1 或 R2 子目录。separation.json 中 optimal_rho 表示在该有限标定表、所有确定性无记忆策略内证得最小长期差值。upper_bound_only 表示只有可行上界。这个过程不参与 V04 计时。
- **第四章**　cache 先额外预热一帧再重置历史，H1 发非空块，C0 检查只删，C1 增加恢复判据。有效窗口中 C1 的 false_accept 与 false_reject 应为 0，C0 可有误拒。先比较每帧 payload_B 加 control_B，再看累计建表、整段时间和 P95。root_metadata_B 单列。time 中 NA 表示没有额外验真。C1 重扫主卡几何，掩码判断在主机完成，远卡仍完整绘制。当前实现验证能否省回传。
- **选项**　`TRANSPORT=host` 强制主机中转。`TILE=16` 或 `TILE=64` 用于 cache。`ZOOM=2` 为两倍放大。对 W5 原分辨率可用 `PART=partitions/R1.part bash research.sh cache R1 W5 60 check`。无 GPU 时可用 `BACKEND=cpu WIDTH=320 HEIGHT=180 bash research.sh cache R1 W6 12 check`。CPU 结果只作流程检查。
- **错误定位**　若有错误像素，先保存第一个失败帧号、对应显隐组、法向和模式。用相同参数强制主机中转分离传输问题，再用 H1 和单卡确认。清单不自动以另一方法填补失败行。若 NVCC 报 sm_89 无效，检查实际 PATH 和 CUDA 13.2 开发镜像。

## 7　清单执行与结果映射

```bash
python3 batch.py --batch V06 --dataset R1
# 先走一次最小 CPU 链路，可选
python3 batch.py --batch V06 --dataset R1 --cpu --execute
# 单组正式 GPU 校验与计时
python3 batch.py --batch V06 --dataset R1 --execute
```

默认只预览，加 --execute 才开始。--cpu 只在低分辨率下检查短片段，不计入 GPU 计划。--host 为整批强制主机中转。完整复跑在 R2 准备好后执行下列独立命令组。单组试跑和小样不并入正式统计，已跑完的完整批次无需重复。

```bash
set -e
sha256sum -c SHA256SUMS
python3 verify_v3.py
bash run.sh probe
python3 prepare.py R1
python3 prepare.py R2
for b in V01 V03 V05 V06 V02 V07 V08 V09; do
  python3 batch.py --batch "$b" --dataset both --execute
done
```

离线按第 4 节准备 R2 后可跳过上面的 R2 下载。V03、V04 任一入口都会标定并执行 V04，循环只列 V03。若 R2 下载较慢可先使用 --dataset R1。V01、V08 会读取预制分区，V02、V07 放大两倍。新目录下的 batch.log 记录命令、编译、环境和输入摘要。校验及计时都成功后才写 completed.csv。布局与缓存的逐帧文件以 run_id 命名。V03 的 pair_times.csv 从 0 开始计轮，清单 repeat_id 为 rep+1。V04 的 check_online.csv、time_online.csv 分别按校验 0 和计时 1–5 记录，以模型、rep 和 policy 对应清单。V03、V04 的一条逻辑回放可分散在同一张输出表的多行。归档和回传见第 5 节。

## 8　尚需验证的边界

V01–V09 共 490 条，含校验、标定和计时。本地四张 RTX 4090 已在 CUDA 13.2、`ARCH=sm_89` 和主机中转配置下完成全部 490 条，详见项目进度表。T31–T43 和 X01 保留为旧版研究任务。cpu_checks.csv 和 v3_cpu_checks.csv 是主机端验算。

## 9　优先挑战论文主张的两组补充对照

这两组对照单独运行，费用另计。先执行 60 帧的小样，再按需把帧数改为 600。正式试验两模型都做，重跑时顺序轮换。

```bash
bash research.sh feedback R1 W7 60 time
METHODS="C0 Cfast C1" bash research.sh cache R1 W6 60 check
METHODS="Cfast C1" bash research.sh cache R1 W6 60 time
```

**T32 反馈对照**　feedback.csv 中 equal 是固定分屏，rate50 按已完成的每卡行吞吐反馈调整下一帧条带，保留一半旧行数。两者均计每卡绘制事件，检查轮 rep=0，计时轮 rep=1–5。每一帧 rows0 至 rows3 的和等于图高。local0_ms 至 local3_ms 为每卡清屏到着色耗时，ms 包含分配更新、合成和同步，remote_B 为逻辑字节。反馈依赖实时时钟，检查轮和计时轮可能走不同分配。此实现是 2025 年 Leria 等工作反馈思路在地层面上的适配。gVulkan 的独立像素划分另做。

**T41 轻量对照**　Cfast 从锚帧全局胜者 ID 重算对应保留阈值，跳过扫描其他片元，不分配阻挡组临时表。检查它和 C0 的逐帧复用、错误、包数。正式对比每轮按 Cfast C1 和 C1 Cfast 交替，分别保留五次，使用相同设备和同一段轨迹。两组对照都需计入自身计时与重建开销。

## 10　读配对结果

完整的 GPU 批次会自动汇总。每个 OUTPUT 目录的 replays.csv 按计时遍记录首帧、P50、P95、最大值、总时和两种帧预算的超限率。合成实验还列逻辑字节、主卡元数据和建表，序列实验另列模型差与界。paired.csv 使用同模型、同轮次、同规格的配对差，统一按“本方法减参照”计算，负值表示耗时降低。V01、V02 参照 single，V04 参照 greedy，V05–V09 参照 H1。delta_p95_ms 是五个配对差的中位数，Q1 与 Q3 采用包含端点的分位数。完整计时中保留锚帧与重建。需要重新生成时运行 `python3 summarize.py results/本次完整GPU目录`。脚本会拒绝 CPU 预览和缺失校验的数据。跨批次及补充对照单独分析。
