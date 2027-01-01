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

三维地质模型是资源勘探、工程地质、地下水模拟与地质灾害分析的重要数据载体。交互式移动裁剪平面、隐藏或恢复地层，可以使用户观察模型内部的层位接触、构造切割和空间叠置关系。然而，当模型包含亿级三角形时，逐帧完整绘制会反复处理大量投影位置和可见性均未变化的图元。可见性缓冲和 64 位原子最小值使逐像素局部可见性能够直接在 GPU 上维护，sort-last 并行绘制又使这些局部结果分散到多张显卡上。由此产生两个相互关联的问题：一方面，当前帧合成图像正确，并不表示下一帧各显卡保存的局部键仍然有效；另一方面，多位用户共享同一渲染服务器时，模型几何可以共享，但相机、裁剪阈值、显隐状态和候选结构是用户的私有视图状态，无法直接共享。

本文围绕上述问题，按“检测、避免、优选”的顺序研究单会话固定视图下的增量可见性维护，并在此基础上讨论多用户共享 GPU 时的视图状态放置与帧时调度。第三章将静止视点下每个分区的局部可见性状态表示为“分区—像素—最小键”，给出失效后恢复的覆盖性条件和增量更新协议；把旧胜者失格与新增合格片元两种事件合并为一次选择性重绘，并用局部键差分维护合成端副本。为减少反复裁剪时的几何访问，第三章进一步研究带裁剪坐标下界的有序候选表、有限前缀缓存与背景判定，并在已知视图驻留长度、单帧预算和显存上限下联合选择缓存方式与 GPU 数量。实验以 REGIS II、DGM 和瑞士 GeoMol17 模型为对象，覆盖 1080p 与 4K、单卡至四卡、固定帧频轨迹和留出相机等条件。在受测条件下，单键联合方法相对完整绘制 V 在五条显隐序列上节省 10.04%–31.98% 的整段耗时；带界有序表相对有序表在 REGIS II 的 4× 固定视图上节省 33.79%–81.28% 的整段时间；联合配置选择在 E5 的 72 个留出条件上把平均整段相对损失由固定四卡、允许八法预选时的 14.76% 降至 5.93%。2 ms 帧时上限下仍有 7 个条件超出限制，而在 E2 的 REGIS II 中频、1080p 条件下，1 ms 压力刻度下的可行配置均为四卡；受测的 1080p、60 Hz 条件下没有发现单卡不足的证据。上述结果表明，多卡的优势主要出现在视图重建频繁或严格帧时预算等条件中，不能概括为任意工况下的普遍加速。

第四章研究多用户共享 GPU 时的视图状态放置与帧时约束调度。该章将每用户随裁剪阈值变化的候选表压缩为逐像素可胜区间，给出保证每个合法阈值有两条独立查询路径的四卡双覆盖预算，并在逐卡显存配额下比较两张整表、独立分段与联合分段的静态容量和尾延迟。主实验让 31 个模型的 62 个会话同时渲染，在五档同步负载下比较模型副本放置与建表时机；100 对配对复测中，逐周期建表全部缩短了四卡累计服务时间，五个同步档的节省率为 1.87%–16.84%。75% 同步、60 个种子的长回放共 13,392,000 帧全部按时完成，单侧 95% 精确二项下限为 95.13%。另以 240 轮消融说明 6 ms 余量与耗时反馈对逐用户尾延迟的作用，并在四副本热点模型上比较持久源表、预分配表池和准入的容量—尾延迟权衡。结果表明，几何副本与每用户视图状态应分别计量，建表机会应允许延后，准入与表池需要在接纳人数与逐人达标之间取舍。本稿只报告已经完成并独立复核的批次；三策略长测、变长视图段、并发边界和跨区域确认仍在进行，详见 4.5.9 节。

**关键词：** 三维地质模型；交互式剖切；增量可见性；多 GPU 并行绘制；视图状态放置；帧时调度

<!-- PAGEBREAK -->

# Abstract

Interactive clipping of three-dimensional geological models is an important way to inspect internal stratigraphic relationships. When a model contains hundreds of millions of triangles, however, redrawing all candidate geometry every frame repeatedly processes primitives whose projection and visibility have not changed. Visibility buffers and 64-bit atomic minima make it possible to maintain per-pixel local visibility on the GPU, while sort-last parallel rendering distributes these local results across multiple devices. The current composite can be correct even when some local keys saved on individual GPUs are no longer valid. In a multi-user rendering server, model geometry may be shared, but each user's camera, clipping threshold, hidden-layer set, and candidate structures are private view states.

This thesis studies incremental visibility maintenance for a single session with a fixed view, and uses the resulting cost model as a starting point for view-state placement and frame-time scheduling in a multi-user setting. Chapter 3 represents local visibility as a per-partition, per-pixel minimum key and gives covering conditions and an incremental protocol for restoring a valid result after a clipping or visibility edit. Invalidated winners and qualifying new fragments are combined into one selective redraw, and local-key deltas maintain the compositor-side copies. The chapter also studies ordered candidate tables with clipping-coordinate lower bounds, finite-prefix caching, and background determination, and selects a cache organization and GPU count under a known view-residency length, frame-time limit, and memory limit. Experiments use the REGIS II, DGM, and Swiss GeoMol17 models, at 1080p and 4K with one to four GPUs, fixed-frame-rate traces, and held-out cameras. In the tested conditions, the single-key joint method reduces the whole-segment latency by 10.04–31.98% relative to full redraw; the bounded ordered table saves 33.79–81.28% of the whole-segment time relative to the ordered table in the REGIS II 4× fixed-view conditions; and the joint configuration selection reduces the average relative loss from 14.76% to 5.93% on the 72 held-out conditions of E5. Seven conditions still exceed a 2 ms frame-time limit, and for the REGIS II medium-frequency 1080p case under the 1 ms pressure scale, all feasible configurations use four GPUs. Under the tested 1080p, 60 Hz conditions, no evidence was found that a single GPU is insufficient. The advantage of additional GPUs is therefore conditional: it appears when view reconstruction is frequent or when the frame-time budget is tight, and is not a general throughput claim.

Chapter 4 studies view-state placement and frame-time-constrained scheduling when multiple users share GPUs. It compresses each user's candidate tables into per-pixel winnable intervals, derives the minimum per-GPU table budget that guarantees two independent query paths for every legal threshold, and compares two full tables, independent splits, and joint splits under per-card memory quotas. In the main 31-model, 62-session experiment, model-replica placement and table-build timing are compared under five synchronization levels. Across 100 paired replays, building tables on later update frames always reduced the four-GPU cumulative service time, with savings of 1.87–16.84% over the five levels. A 60-seed long replay at 75% synchronization completed all 13,392,000 frames on time; the one-sided 95% exact binomial lower bound is 95.13%. A 240-round ablation quantifies the roles of the 6 ms margin and execution-time feedback, and four-replica hotspot experiments compare persistent source tables, preallocated table pools, and admission in terms of capacity and tail latency. The results show that geometry replicas and per-user view states should be accounted separately, that table builds can be deferred, and that admission and table pools trade accepted users against per-user compliance. Confirmations for the three-policy long run, variable view segments, concurrency boundaries, and cross-region transfer are still in progress and are not claimed here.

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
