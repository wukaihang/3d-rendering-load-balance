# 面向多租户云渲染的超显存地质模型多 GPU 数据分配与交互感知负载均衡

2026 年 12 月 23 日　计算机专业硕士学位论文实验工作区 V4

最新讨论见 [V5 联合优化与多 GPU 审稿复核](文献综述/云渲染联合优化与多GPU审稿复核V5.md) 和 [探索性实验与复算](outputs/geo-cloud-review-20261223/README.md)。V5 建议第三章独立研究渲染、编码与传输，第四章合并数据分配、调度与负载均衡。下文保留原实验方案，章节编号沿用 V4。

[近五年云渲染研究与选题评估](文献综述/多租户地质云渲染近五年研究与选题.md) · [29 项文献与对照设计](文献综述/云渲染近五年文献矩阵.csv) · [可见性与分片实验](outputs/geo-cloud-study-20261223/README.md)。

云端四张 RTX 4090 同时服务多个地质解释团队。主实验选择**完整紧凑模型超过单卡可用显存、租户总请求量超过两卡按时服务能力**的工作负载。固定地层面和断层面的不透明绘制精度，比较相同卡数下所有租户同时达标的最大并发数及最差租户的尾延迟。

- **第三章研究数据分配。** 按地层、断层和空间区域分片，利用单次操作内的共同访问与不同租户的同时访问决定主副本位置，计入峰值显存、调入和合成。
- **第四章研究交互感知负载均衡。** 从显隐、恢复、剖切方向和跨区跳转估计活跃簇变化，在配额和服务时限下选择就近排队、使用副本、拆帧、预取或迁移。

[两章研究方案](四卡地质渲染创新点建议.md) · [相近工作与差异](refine-logs/RECENT_BASELINES.md) · [实验矩阵和准入判据](refine-logs/EXPERIMENT_PLAN.md) · [进度](refine-logs/EXPERIMENT_TRACKER.md) · [审稿复核](地质渲染审稿复核.md)

## 真机预实验已找到超过两卡的工作点

两个独立的合成断块工程各 28 GiB，合计 56 GiB。8 个逻辑租户通过本机 TCP 各发 60 次请求/秒，跨区遍历全部断块，每次只选 1 GiB。时限暂定 33.33 ms，从请求计划发出算到服务端完整 RGBA 就绪。下表先逐轮取最差租户，再取三轮中位数。

| 固定分片 | 绘制需求（卡当量） | 每轮额外调入 | 最差租户 P95 | 每轮达标租户 |
|---|---:|---:|---:|---:|
| 两卡 | 2.407 | 10 GiB | 1746.37 ms | 0/8 |
| 三卡 | 2.390 | 0 | 8.53 ms | 8/8 |
| 四卡 | 2.370 | 0 | 5.79 ms | 8/8 |

两卡在热区无缺页时仍跟不上 60 Hz 输入，降至 30 Hz 可全部达标。**三卡固定分片已能服务这组均匀负载。** 这是服务端容量标定，尚未验证真实工程、跨租户资源隔离、广域网体验或新调度方法的收益。下一步用更强的双卡流式实现复核边界，并在同卡数下测试同步恢复与热点移动。

[预实验报告与离线复核](outputs/rtx4090-cloud-20261223/多租户容量预实验.md) · [逐轮统计](outputs/rtx4090-cloud-20261223/rounds.csv) · [逐租户统计](outputs/rtx4090-cloud-20261223/tenants.csv) · [探针代码](deploy/rtx4090/cloud/) · [上机说明](deploy/rtx4090/README.md)

## 为什么调整研究主线

V3 的 490 条正式回放中，原始 R1、R2 在全景和放大时均由单卡胜出。R2 四卡整图回传及等待约占平均帧时的 96.5%。人工细分到 3.61 亿面后，四卡非空图块回传 H1 全景 P95 为 4.88 ms，但每卡仍存有完整的 14.45 GB 几何。旧图块复用 C1 在固定视角往返剖切时有收益，频繁转向时反而变慢。V4 保留 H1 与逐像素校验，布局切换和 C1 转为诊断与消融。

## 历史数据与复现资料

| 需要解决的问题 | 当前入口 |
|---|---|
| RTX 4090 四卡全量实验，490/490 已验收 | [全量报告](outputs/rtx4090-full-20261222/四卡全量实验报告.md) · [逐轮计时](outputs/rtx4090-full-20261222/tables/replays.csv) · [配对结果](outputs/rtx4090-full-20261222/tables/paired.csv) · [原始归档](outputs/rtx4090-full-20261222/geo-full-rtx4090-20261222.tgz) |
| 第三章多卡收益条件，独立探索性诊断 | [文献对照与路线建议](outputs/rtx4090-ch3-diagnosis/第三章多卡收益条件与路线建议.md) · [分段计时](outputs/rtx4090-ch3-diagnosis/stages.csv) · [密度扫描](outputs/rtx4090-ch3-diagnosis/scale.csv) · [切换测试](outputs/rtx4090-ch3-diagnosis/switch.csv) |
| 第三章如何扩大规模，单场景和多会话如何取舍 | [近年方法与路线评估](outputs/rtx4090-ch3-capacity/大场景与多会话路线评估.md) · [3.61 亿面短测](outputs/rtx4090-ch3-capacity/summary.csv) · [单卡优化对照](outputs/rtx4090-ch3-capacity/direct_summary.csv) |
| V3 旧版对照、消融、数据、指标与机时 | [实验矩阵](outputs/geo-matrix-20261222/四卡地质渲染实验矩阵.xlsx) · [清单](outputs/geo-matrix-20261222/GPU回放清单.csv) · [交互状态](outputs/geo-matrix-20261222/交互状态序列.csv) · [分组](outputs/geo-matrix-20261222/真实模型分组清单.csv) |
| 部署与打包 | [部署和排错](deploy/rtx4090/README.md) · [打包脚本](deploy/rtx4090/package.py) |
| 四卡预实验与部署 | [部署与验证记录](outputs/rtx4090-pilot/四卡服务器部署与验证记录.md) · [启动评估](outputs/rtx4090-pilot/本地四卡全量实验启动评估.md) · [预实验归档](outputs/rtx4090-pilot/geo-results-rtx4090-20261222.tgz) |
| 综述与引文 | [综述](文献综述/地质三角网交互渲染文献综述.md) · [引文记录](文献综述/引文核对与选文记录.csv) · [说明](文献综述/综述方法与引文说明.md) |
| 导入文献管理器 | [总库 BibTeX](地质渲染文献库.bib) · [RIS](地质渲染文献库.ris) · [实际引用 51 篇](文献综述/综述引用文献.bib) · [检索记录](地质渲染检索记录.md) |

## 在本机复现 V3 单会话实验

实验设备固定为本机四卡 RTX 4090（CUDA 13.2、`sm_89`、主机中转）。先执行 `python3 deploy/rtx4090/package.py` 生成 `outputs/rtx4090-pilot/geo-rtx4090.tar.gz` 后解压到空目录，进入 `geo-rtx4090` 做以下短测。R1、R2 均可用 `prepare.py` 下载准备，离线方式见[部署说明](deploy/rtx4090/README.md)第 4 节。

```bash
set -e
unset PYTHONPATH
export ARCH=sm_89  # 固定 RTX 4090
sha256sum -c SHA256SUMS
python3 verify_v3.py
python3 prepare.py R1
bash run.sh probe
bash run.sh check R1 W5 8
bash research.sh switch R1 W7 60 time
bash research.sh feedback R1 W7 60 time
METHODS="H1 C0 Cfast C1" bash research.sh cache R1 W6 60 check
python3 batch.py --batch V06 --dataset R1
```

最后一行只预览，追加 --execute 执行。首轮 V01–V09 为 490 次逻辑回放，V03 与 V04 联动。正式批次按第 7 节执行，读取 replays.csv 和 paired.csv。优先看单卡对固定布局、cycle 对 greedy、C1 对 H1 和 Cfast。T32 的反馈条带、反例分离及 T41 的轻量对照独立于清单。T31–T43 是旧版研究计划，V4 实验另按 M 系列登记。

## 版本与范围

[项目清单](MANIFEST.md)登记当前成果。V3 原始协议附在新版文档末尾，旧版综述、实验矩阵与回放清单保留设计时口径，进度以当前跟踪表为准。旧稿和阶段快照可从 Git 历史追溯。仓库根目录运行 `python3 deploy/rtx4090/verify_v3.py` 可验算离散模型。部署包由 `deploy/rtx4090/package.py` 生成，包含当前更新后的文档。
