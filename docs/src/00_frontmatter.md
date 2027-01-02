中国地质大学（武汉）

硕士学位论文

**面向交互式地质模型的多 GPU 可见性维护与视图调度研究**

Research on Multi-GPU Visibility Maintenance and View Scheduling for Interactive Geological Models

分类号：____________　　密级：____________

UDC：____________　　学号：____________

作者姓名：____________

学科专业：____________

研究方向：计算机图形学与可视化

指导教师：____________

培养单位：____________

完成日期：____________

<!-- PAGEBREAK -->

# 原创性声明（占位）

> 【占位】本页按学校研究生院当年度的学位论文模板替换为“学位论文原创性声明”和“学位论文版权使用授权书”。作者、导师签字与日期待定稿时填写，不在正文中预填。

<!-- PAGEBREAK -->

# 摘要

在三维地质模型中，移动裁剪面和切换地层显隐可用于观察地下界面的空间关系。对亿级三角形模型逐帧完整绘制，会反复处理大量可见性未变的图元。多 GPU 并行绘制还需维护各卡的局部可见性，当前合成图像正确并不能保证下一帧可以沿用各分区保存的结果。多位用户共享服务器时，同一模型的几何可以复用，各用户的相机和编辑状态却独立变化，同时换视图会使重建开销集中到少数帧。

针对单会话内的连续编辑，本文以各分区逐像素保存的最小键表示局部可见性，给出固定视图下旧键失效与恢复的条件。将失效位置的恢复与新增合格片元的检查合并为一次选择性重绘，用局部键差分维护合成端副本。进一步以裁剪坐标下界加速有序候选表查询，根据视图驻留长度、帧时预算和显存上限联合选择缓存方式与 GPU 数量。

在 REGIS II、DGM 和 GeoMol17 数据上进行单卡至四卡实验。四卡主对照中，单键联合方法在五条显隐序列上比完整重绘节时 10.04%–31.98%。在 REGIS II 的 90 个 4× 固定视图条件下，引入裁剪下界使有序表的整段耗时减少 33.79%–81.28%。在 72 个留出条件上，联合选择相对实测最快配置的平均整段损失为 5.93%，固定四卡并允许预选八种方法时为 14.76%。按 2 ms 上限筛选后仍有 7 个条件超限，均发生在瑞士窗口的视图起始帧。

针对多用户共享 GPU 的情形，本文由逐像素可胜区间构造最小局部候选表，推导四卡对任一合法裁剪阈值提供两条独立查询路径所需的最低单卡表预算。在 REGIS II 热点模型的固定到达次序与 12 GB 单卡表配额下，独立分段、联合分段和两张整表分别可容纳 61、67 和 71 人。为分散集中重建开销，调度器按剩余帧时和后续更新收益逐周期决定是否建表。在 31 个模型、62 个会话、每段 15 帧的五档同步负载下，逐周期决策相对仅段首决策在 100 对短测中均缩短四卡累计服务时间，各档节时率为 1.87%–16.84%。

在 75% 强制同步下，逐周期策略相对仅段首策略在 62 人和 86 人配对长测中分别节时 16.83% 和 12.27%，整轮响应时间第 99 百分位数的配对差中位数分别为 +0.232 ms 和 −0.788 ms。在预先锁定的 86 人负载点，逐周期策略的 60 轮独立回放均满足每人迟到率不超过 1% 的要求，全员达标概率的单侧 95% 精确置信下限为 95.13%。当实际视图仅持续 5 帧而仍按 15 帧估计时，62 人、75% 强制同步下累计服务时间反而增加 43.48%。这些结果表明，视图持续时间决定建表成本能否收回，逐用户响应和累计服务时间需要分别评价。

**关键词：** 三维地质模型；交互式剖切；增量可见性；多 GPU 并行绘制；视图状态放置；帧时调度

<!-- PAGEBREAK -->

# Abstract

Interactive clipping and layer visibility changes reveal the spatial relationships between subsurface interfaces. Redrawing geological models with hundreds of millions of triangles repeats much of the same work across frames. In multi-GPU rendering, a correct composite image can conceal stale visibility records on individual GPUs. On a shared server, users can share geometry, but their cameras and edits evolve independently. Simultaneous view changes can therefore concentrate the cost of rebuilding private state into a few frames.

For a single session, this thesis represents visibility by the minimum key at each pixel in each partition and establishes when a fixed-view edit invalidates that key and how to restore it. A single selective redraw restores affected pixels and tests newly eligible fragments. Local key differences update the copies held by the compositor. A clipping-coordinate lower bound accelerates queries on ordered candidate tables. The system jointly selects a cache organization and GPU count using view duration, the frame-time budget, and available memory.

Experiments on REGIS II, DGM, and GeoMol17 used one to four GPUs. In the main four-GPU comparison, the single-key method reduced total rendering time by 10.04%–31.98% relative to full redraw across five layer-visibility sequences. Adding the lower bound reduced total time by 33.79%–81.28% across 90 fixed-view conditions at 4× magnification on REGIS II. Across 72 held-out conditions, the mean time penalty relative to the fastest measured configuration fell from 14.76% with four GPUs and a choice of eight methods to 5.93% with joint selection. Seven configurations selected under a 2 ms limit exceeded that limit on the first frame of a view in the Swiss data.

For concurrent sessions, the method constructs minimal local tables from the intervals of clipping thresholds over which each fragment can win a pixel. It establishes the minimum per-GPU table budget for four GPUs to provide two independent query paths for every admissible threshold. For a fixed arrival order on the REGIS II hotspot model and a 12 GB table quota per GPU, independent splits, joint splits, and two full copies accommodated 61, 67, and 71 users, respectively. The scheduler reassesses table construction every frame using the remaining GPU time and expected savings on subsequent updates. With 31 models, 62 sessions, and 15-frame views, the policy reduced cumulative service time across four GPUs in all 100 paired short replays relative to allowing builds only at the start of a view. Savings ranged from 1.87% to 16.84% across five synchronization levels.

At 75% forced synchronization, the per-frame policy saved 16.83% and 12.27% relative to the start-only policy in paired 60-second replays with 62 and 86 users, respectively. The median paired changes in the 99th percentile of response time were +0.232 ms and −0.788 ms. At the prespecified load of 86 users, every user met the 1% late-frame limit in all 60 independent runs of the proposed policy. The one-sided 95% exact lower confidence bound on the probability of joint compliance was 95.13%. When views lasted only five frames and the estimate remained at 15, cumulative service time increased by 43.48% with 62 users at 75% forced synchronization. View duration thus determines whether subsequent updates recover the build cost, and per-user response requires separate evaluation alongside cumulative service time.

**Keywords:** 3D geological model; interactive clipping; incremental visibility; multi-GPU rendering; view-state placement; frame-time scheduling

<!-- PAGEBREAK -->

# 目录

> 【目录占位】当前按章节列出标题；页码将在定稿排版时由 Word/Typst 自动生成。

- 原创性声明（占位）
- 摘要
- Abstract
- 第一章　绪论
  - 1.1　研究背景与意义
  - 1.2　国内外研究现状
  - 1.3　研究问题与研究目标
  - 1.4　研究内容与主要贡献
  - 1.5　论文组织结构
- 第二章　相关理论与技术基础
  - 2.1　三维地质模型交互可视化与剖切
  - 2.2　增量可见性与时间相干性
  - 2.3　多片元表示与可见性缓冲
  - 2.4　多 GPU 并行绘制与图像合成
  - 2.5　多用户渲染服务与资源调度基础
  - 2.6　研究现状评述
  - 2.7　本章小结
- 第三章　面向交互式地层裁剪的多 GPU 增量可见性维护
  - 3.1　引言
  - 3.2　基于选择性重绘与局部键差分的增量绘制方法
  - 3.3　基于裁剪坐标下界的多片元查询方法
  - 3.4　基于视图驻留长度的缓存方式与 GPU 数量联合选择
  - 3.5　实验设计与评价指标
  - 3.6　对比实验与结果分析
  - 3.7　本章小结
- 第四章　面向多用户地质模型交互渲染的视图状态放置与帧时约束调度
  - 4.1　引言
  - 4.2　视图候选表的可胜区间与最小局部表
  - 4.3　四卡双覆盖与多用户联合放置
  - 4.4　多模型副本放置、逐周期建表与准入控制
  - 4.5　实验设计与结果分析
  - 4.6　本章小结
- 第五章　总结与展望
  - 5.1　工作总结
  - 5.2　主要结论
  - 5.3　研究不足
  - 5.4　未来工作
  - 5.5　结束语
- 参考文献
- 附录 A–S
- 致谢（占位）
- 攻读学位期间成果（占位）

<!-- PAGEBREAK -->
