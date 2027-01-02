学校代码：10491　　　　　研究生学号：

中国地质大学

硕士学位论文

**多 GPU 服务器上交互式地质模型的可见性维护与视图调度研究**

姓　　　名：

学 科 专 业：　计算机科学与技术

指 导 教 师：

培 养 单 位：　计算机学院

二○二七年　　月

<!-- PAGEBREAK -->

A Dissertation Submitted to China University of Geosciences

For the Master’s Degree

**Visibility Maintenance and View Scheduling for Interactive Geological Models on a Multi-GPU Server**

Master Candidate：

Major： Computer Science and Technology

Supervisor：

China University of Geosciences

Wuhan 430074 P.R. China

<!-- PAGEBREAK -->

# 学位论文原创性声明

本人声明，所提交的学位论文为本人在导师指导下开展研究取得的成果。文中引用的资料和他人的研究成果均已注明来源。对本研究作出贡献的个人和集体，均已在论文中说明。本人对本声明及论文内容承担相应责任。

学位论文作者签名　　　　　　　　　　年　　月　　日

## 学位论文版权使用授权书

本人知悉中国地质大学（武汉）关于学位论文保存和使用的规定，同意学校保存本论文的纸质版和电子版，按规定向有关部门或机构提交论文副本，供查阅和借阅。本人授权学校按规定将论文的全部或部分内容编入相关数据库供检索，并以影印、缩印或扫描等方式保存和汇编本论文。

本论文的公开方式　□ 公开　　□ 保密，解密后适用本授权书

学位论文作者签名　　　　　　　　　　年　　月　　日

指导教师签名　　　　　　　　　　　　年　　月　　日

<!-- PAGEBREAK -->

# 摘要

在同一视图下连续剖切地质模型时，某一分区的可见片元被裁去后，其他分区的遮挡可能使当前图像保持不变。下一次编辑解除遮挡时，过期的局部结果就会显露。本文研究多图形处理器（GPU）服务器上的局部可见性维护，以及多用户共享设备时的视图状态放置与建表调度。

单键联合方法在每个分区的每个像素保存最小合格键，一次重绘同时恢复失效位置并检查新增片元，再同步变化的键。在几何筛选保守、采样、编号和单精度浮点（FP32）运算路径与参考一致的条件下，受测键与颜色逐位相符。四卡五条显隐序列较完整重绘节时 10.04%–31.98%。带界有序表按键排序，用最小裁剪坐标判定背景。给定视图驻留长度，联合预选缓存和卡数的整段相对损失在 72 个条件上平均为 5.93%，其中 REGIS II 为 0.105%，瑞士两窗口为 8.84%，后者仅 12/48 命中最快配置。按各指标最优值计算，帧时第 95、99 百分位数（P95、P99）和最长帧平均损失为 74.71%、97.85% 和 152.85%。

对四卡几何副本就绪、每卡至多一张连续表、等额预算且每个阈值须有两条独立查询路径的情形，由片元可胜区间推导最低单卡预算。REGIS II 热点在每卡 12 GB 档采用两张整表，静态可装 71 人并通过 180 帧短测，另在预留 256 MiB 的布局下确认 68 人连续运行 3,600 帧。

多模型调度采用 31 个模型各两份预加载几何，每会话按需建整表。仅段首策略只在换视图时决定是否建表，逐周期策略每帧重估剩余收益。固定名单、预热、60 Hz、75% 强制同步且已知段长为 15 帧时，62 人和 86 人每人回放 3,600 帧，逐周期相对仅段首的累计服务时间配对节时率中位数分别为 16.47% 和 11.94%，响应 P99 分别变化 +0.232 和 −0.788 ms。在固定的 Q 方向 1× 投影序列（Q1）上，86 人长测中单键、仅段首和逐周期三种策略各有 60/60 轮满足每人迟到率不超过 1% 的要求。按相位抽样，三者全员达标概率的单侧 95% 下限均为 95.13%。实际段长为 5 帧却按 15 帧估计时，62 人短测的配对服务时间增幅中位数为 43.86%。

**关键词：** 三维地质模型；交互式剖切；增量可见性；多 GPU 绘制；视图调度

<!-- PAGEBREAK -->

# Abstract

During interactive clipping, an occluder can hide a stale result on one graphics processing unit (GPU) until a later edit. This thesis studies visibility within one session and scheduling across sessions on a multi-GPU server.

The single-key joint method stores the minimum eligible key per pixel and partition. One redraw restores invalidated pixels and tests newly eligible fragments. Changed keys update the compositor. With conservative filtering and the same sampling, identifiers and FP32 operations as the reference, tested keys and colors matched bit for bit. Four GPUs saved 10.04%–31.98% over full redraw on five sequences. A key-ordered table uses a lower bound on clipping coordinates to identify background. Given view duration, joint cache and GPU selection incurred a mean time penalty of 5.93% across 72 conditions, averaging 0.105% on REGIS II and 8.84% on two Swiss windows. Only 12 of 48 Swiss cases matched the fastest configuration. Mean penalties against the respective minima for the 95th and 99th percentiles (P95 and P99) and maximum frame time were 74.71%, 97.85% and 152.85%.

Winning intervals yield a minimum equal budget for four GPUs with resident geometry, at most one contiguous table each and two independent paths per threshold. Two full tables per user fit 71 REGIS II users in the 12 GB tier for 180-frame tests. A separate layout with a 256 MiB reserve supported 68 users for 3,600 frames.

For 31 models with two preloaded replicas each, the scheduler uses one private full table per session when built. It reassesses construction every frame using remaining frame time and expected savings. With fixed rosters, warm-up, 60 Hz, 75% synchronization and known 15-frame views, median paired service time savings over start-only decisions in 3,600-frame runs were 16.47% and 11.94% for 62 and 86 users. Response P99 changed by +0.232 and −0.788 ms. At 86 users on the fixed 1× sequence for view Q (Q1), all three policies, including single-key rendering, met the 1% late-frame limit for every user in 60 of 60 runs each. Each one-sided 95% lower bound under phase sampling was 95.13%. For five-frame views estimated at 15, median paired service time rose 43.86% at 62 users.

**Keywords:** Geological models; Interactive clipping; Incremental visibility; Multi-GPU rendering; View scheduling

<!-- PAGEBREAK -->

# 目录

<!-- TOC -->
