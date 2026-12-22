# 三维地质模型交互渲染与多 GPU 负载均衡文献导读

**检索日期**　2026 年 12 月 22 日　·　**对象**　地层面和断层面三角网、交互剖切与显隐、单机四卡协同绘制一帧

[导入 Zotero 或 EndNote 的 RIS](地质渲染文献库.ris)　·　[LaTeX / BibTeX](地质渲染文献库.bib)　·　[检索记录](地质渲染检索记录.md)

共 38 篇研究文献，其中 23 篇期刊论文、14 篇会议论文、1 篇预印本。另附 1 条更正。正式论文中，15 篇发表于 2022—2026 年。中文论文 6 篇。下文按相关性和研究用途组织，每项研究只在主表出现一次。作者、题名、载体和标识符见对应条目，完整著录与检索编号可在两套文献库中查询。

## 一　先读这八篇

| 优先顺序 | 论文 | 阅读时要回答的问题 |
|---|---|---|
| 1 | [A06 Xiao 等，2026](https://doi.org/10.18494/SAM6369) | 视觉上剖掉一层，GPU 还需要提交和处理多少几何？看实验环境、切片计时范围及未生成的几何结果。 |
| 2 | [A03 王振娟等，2023](https://www.dqxxkx.cn/CN/10.12082/dqxxkx.2023.220589) | 如何把地层面和断层面划为相邻三角形簇？哪些分块步骤已有中文论文实现？ |
| 3 | [B03 Feuerstein 等，2017](https://doi.org/10.1007/s10951-016-0484-y) | 同一个离线分配如何应对不同任务子集？论文最坏完成时间与你的超均值偏差有什么区别？ |
| 4 | [B06 Maas，2026](https://doi.org/10.4230/LIPIcs.ESA.2026.12) | 只靠局部移动就能改善多个约束时，按最坏显隐组合挑选候选还能带来什么收益？ |
| 5 | [C04 Lipinksi 等，2021](https://doi.org/10.1109/ldav53230.2021.00012) | 单帧移除空像素已能节省多少回传？还剩多少非空且跨帧未变的块？ |
| 6 | [C06 Grosset 等，2016](https://doi.org/10.2312/pgv.20161184) | 哪些区域能先交换、先合成？同帧等待与跨帧缓存失效如何分开测？ |
| 7 | [C07 Usher 等，2019](https://doi.org/10.1111/cgf.13702) | 图块的合成归属与绘制任务的执行位置能否分开？谁保存最新有效副本？ |
| 8 | [D01 Ren 等，2021](https://doi.org/10.1109/hpca51647.2021.00065) | 绘制与合成联合调度已有怎样的设计？哪些部分需要硬件支持，哪些可由软件对照实现？ |

## 二　四个候选创新点各自面临什么挑战

| 候选点 | 最接近的既有工作 | 可区分的研究问题 | 优先对照与证伪信号 |
|---|---|---|---|
| 3.1 剖切和显隐下的最大负载偏差 | [B01 Minetto 等，2017](https://doi.org/10.1016/j.cad.2017.07.001)、[B03 Feuerstein 等，2017](https://doi.org/10.1007/s10951-016-0484-y)、[B04 Ergen，2025](https://doi.org/10.4230/LIPIcs.ESA.2025.27) | 对独立组开关与平移剖切，能否用区间事件找出最可能造成卡间等待的状态，且检测代价低于显式状态采样？ | 小模型穷举核对，再与全显估计、随机显隐和均匀剖切采样做等预算比较。若真实最慢卡和估计经常不符，结论仅限几何负载。 |
| 3.2 由最差状态定位调整对象 | [A03 王振娟等，2023](https://www.dqxxkx.cn/CN/10.12082/dqxxkx.2023.220589)、[B05 Schloegel 等，2002](https://doi.org/10.1002/cpe.605)、[B06 Maas，2026](https://doi.org/10.4230/LIPIcs.ESA.2026.12)、[B08 Zellmann 等，2026](https://arxiv.org/abs/2612.06267) | 在相同分簇、预处理时间与绘制调用数约束下，最差状态定位能否减少未见轨迹的等待？ | 每层内等面数轮转、最长轴中分、基于采样场景的多约束图划分。若只是切得更细，固定簇数后收益会消失。 |
| 4.1 分离最终图变化与局部图失效 | [C03 Makhinya 等，2010](https://doi.org/10.2312/EGPGV/EGPGV10/111-120)、[C04 Lipinksi 等，2021](https://doi.org/10.1109/ldav53230.2021.00012)、[C05 Anglada 等，2019](https://doi.org/10.1109/hpca.2019.00014)、[C07 Usher 等，2019](https://doi.org/10.1111/cgf.13702) | 换卡后最终画面可以不变。能否保留各卡过期块标记，在重新合成前补齐并保持逐像素一致？ | 全量、仅非空块、逐块比较、立即刷新所有失效块、只缓存最终图。若出现旧前景残留或打包开销抵消传输节省，收窄主张。 |
| 4.2 候选改派的新增回传与补传 | [D01 Ren 等，2021](https://doi.org/10.1109/hpca51647.2021.00065)、[D02 Steiner 等，2016](https://doi.org/10.2312/pgv.20161185)、[D03 Catalyurek 等，2009](https://doi.org/10.1016/j.jpdc.2009.04.011)、[D04 邵华等，2014](https://www.dqxxkx.cn/CN/10.3724/SP.J.1047.2014.00376) | 将源卡和目标卡受影响的图块分别去重，再考虑历史未刷新块，能否比简单累计通信量更好地挑选改派方案？ | 固定候选集合，对比只看绘制、绘制加传输、逐簇求和、图块并集、并集加补传预测。比较整段轨迹含末次同步的耗时和字节。 |

### 三个会改变实验设计的发现

**裁剪输出要一致。** [A06 Xiao 等，2026](https://doi.org/10.18494/SAM6369) 在矿区数据上使用片元掩码与属性纹理，其论文第 3.1 节记录 RTX 3070 和 WebGL 2.0，结尾说明没有重建显式闭合轮廓。[A07 Chen 等，2026](https://doi.org/10.1080/20964471.2026.2644727) 包含求交、环重建与三角化。若只显示被裁掉一侧的三角网，优先把像素掩码当作同输出的单卡对照。需要可导出剖面时，另测几何重建。不要拿切片子步骤的毫秒数作为四卡整帧时间。

**第三章要报告两个量。** 在可加、非负权重下，所有层都开启时，任意一张卡的绝对工作量达到最大。隐藏部分对象仍可能增大最忙卡与平均值的差。[B03 Feuerstein 等，2017](https://doi.org/10.1007/s10951-016-0484-y) 讨论多场景完成时间，提供目标函数的参照。建议同时报告同一状态的最大卡耗时与最大卡耗时减均值，防止把更均衡误写成更快。若每层均分已足够好，3.2 的价值需要重新评估。

**第四章先测正确性，再测带宽。** [C04 Lipinksi 等，2021](https://doi.org/10.1109/ldav53230.2021.00012) 关注当前帧哪些像素有贡献，[C06 Grosset 等，2016](https://doi.org/10.2312/pgv.20161184) 关心哪些区域已准备好，[C07 Usher 等，2019](https://doi.org/10.1111/cgf.13702) 允许任务和图块分开归属。可用“前景断层从卡 1 改派到卡 2，最终图不变，随后隐藏断层”检验历史失效标记。若只刷新卡 2，卡 1 旧缓存中的断层可能重新出现。分别核对颜色、深度和全局图元 ID，并覆盖空块、等深与反向拖动。此反例是本选题的验证建议。

**检索判断。** 本轮没有定位到同时覆盖上述地质交互、跨卡改派、历史局部图缓存失效和按未来补传代价调度的同条件研究。相邻方法已有多条直接先例，现有检索不能证明首创。尤其应将 3.1 的正部求和视为基础推导，将 4.2 的贡献落实到可比较的决策差异。

## 三　分主题文献表

每行题名链接到可读来源，DOI 链接到书目记录。证据栏说明本轮用到的材料。“原文”表示核看过相关正文段落，“出版摘要”含出版方可见的摘要或节选，“会议”与“期刊”指官方页面的摘要或登记信息。“作者稿”包括已正式发表论文的作者存档版本。最后一列是针对本选题的建议。

### A　地质模型、剖切与显隐

| 编号与用途 | 文献与来源 | 论文研究内容 | 用于本论文时的限制与建议 |
|---|---|---|---|
| **A01**　场景<br>3.1<br>连续剖切 | [基于实时矢量剪切的三维地质体模型序贯剖面可视分析方法](https://ytlx.whrsm.ac.cn/CN/abstract/abstract18295.shtml)<br>陈麒玉、刘刚、李新川、吴冲龙、唐丙寅（2017）· 岩土力学<br>期刊 · [10.16285/j.rsm.2017.05.018](https://doi.org/10.16285/j.rsm.2017.05.018) | 用多线程矢量剪切生成一系列可扫描的地质剖面。 | 借鉴扫描方向、步长、连续帧数。研究对象含地质体剖面拓扑，不能直接等同于开放三角面裁剪。 |
| **A02**　场景<br>3.2<br>模型组织 | [三维地质模型海量数据组织和可视化技术研究](https://www.geophysics.cn/article/doi/10.3969/j.issn.1000-1441.2013.02.005)<br>魏嘉、唐杰、武港山、张杨（2013）· 石油物探<br>期刊 · [10.3969/j.issn.1000-1441.2013.02.005](https://doi.org/10.3969/j.issn.1000-1441.2013.02.005) | 针对层位面、断层面和地层网格，设计外存多分辨率组织、分块与调度。 | 用于说明地层面和断层面的数据特征。比较负载方案时统一 LOD 和驻留状态。 |
| **A03**　重点<br>3.2<br>地质网格分簇 | [一种消除三维地质模型边界裂缝的锁边LOD方法](https://www.dqxxkx.cn/CN/10.12082/dqxxkx.2023.220589)<br>王振娟、花卫华、刘修国、郑鹏、肖旖旎、闻龙（2023）· 地球信息科学学报<br>期刊 · [10.12082/dqxxkx.2023.220589](https://doi.org/10.12082/dqxxkx.2023.220589) | 按网格邻接关系做多级图划分，再锁定簇组边界生成渐进 LOD。 | 空间邻接、近等规模网格簇已有先例。固定初始簇，比较加入交互权重前后的分卡效果。 |
| **A04**　场景<br>3.2<br>空间分块 | [基于3D Tiles的大规模三维地质模型共享技术研究](https://cjournal.hep.com.cn/1001-1749/CN/1159911896615936019)<br>吴龙华、侯建光、朱月霞、李运杰（2024）· 物探化探计算技术<br>期刊 · [原页](https://cjournal.hep.com.cn/1001-1749/CN/1159911896615936019) | 结合半边折叠简化、平面四叉树和纵向切分构造 3D Tiles 地质模型。 | 用作空间划分对照。数据瓦片与第四章屏幕图块应分别定义。原页未列 DOI。 |
| **A05**　场景<br>3.1<br>隐式剖切 | [一种三维地质体模型的隐式剖切方法](https://ch.whu.edu.cn/article/doi/10.13203/j.whugis20200711?viewType=HTML)<br>郭甲腾、代欣位、刘善军、吴立新、李超岭、李丰丹（2021）· 武汉大学学报（信息科学版）<br>期刊 · [10.13203/j.whugis20200711](https://doi.org/10.13203/j.whugis20200711) | 用隐函数表达多种剖切面，由调查源数据生成带属性的剖切面。 | 用作几何剖切与视觉裁剪的边界。隐式地质体的建模时间不并入三角网基线。 |
| **A06**　重点<br>3.1<br>GPU 视觉剖切 | [Lightweight Real-time Slicing Method of 3D Geological Body for Mine Visualization](https://sensors.myu-group.co.jp/article.php?ss=6369)<br>Xiao 等（2026）· Sensors and Materials<br>原文 · [10.18494/SAM6369](https://doi.org/10.18494/SAM6369) | 用片元级像素掩码和属性索引纹理实现矿区切片与属性查询。原文 §3.1 使用 RTX 3070 和 WebGL 2.0，结论说明未重建闭合轮廓。 | 最应先测的单卡思路。固定提交的几何，仅改变可见像素，检验“裁掉一半模型就少一半工作”是否成立。 |
| **A07**　重点<br>3.1<br>网格剖切 | [Web-based BVH-accelerated 3D cross-section clipping via graph-based reconstruction](https://www.tandfonline.com/doi/full/10.1080/20964471.2026.2644727)<br>Chen 等（2026）· Big Earth Data<br>出版节选 · [10.1080/20964471.2026.2644727](https://doi.org/10.1080/20964471.2026.2644727) | 从网格 BVH 找候选三角形，求交并在剖切面上合并端点、重建环和三角化。 | 比较候选筛选成本时只取相同子问题。无封口的开放断层面不要与完整闭环流程直接比较总耗时。 |
| **A08**　相邻<br>3.1<br>地下结构表示 | [Real-time visualization of 3D terrains and subsurface geological structures](https://www.sciencedirect.com/science/article/abs/pii/S0965997817304830)<br>Graciano 等（2018）· Advances in Engineering Software<br>出版摘要 · [10.1016/j.advengsoft.2017.10.002](https://doi.org/10.1016/j.advengsoft.2017.10.002) | 利用 GPU 上的紧凑堆叠表示，实时显示地表和地下结构。 | 说明模型表示会改变瓶颈。该路径与显式三角网光栅化分别讨论。 |
| **A09**　相邻<br>3.1<br>动态地质模型 | [Real-time dynamic 3D geological visualization based on Octree-TEN](https://www.sciencedirect.com/science/article/abs/pii/S0097849325001001)<br>Han 等（2025）· Computers & Graphics<br>出版摘要 · [10.1016/j.cag.2025.104259](https://doi.org/10.1016/j.cag.2025.104259) | 以八叉树和四面体网络组织动态三维地质可视化，涉及破裂网格物理场。 | 区分模型本身更新和静态网格交互。后者才满足当前缓存假设。 |

### B　交互状态建模、负载偏差与网格划分

| 编号与用途 | 文献与来源 | 论文研究内容 | 用于本论文时的限制与建议 |
|---|---|---|---|
| **B01**　重点<br>3.1<br>平行切平面 | [An optimal algorithm for 3D triangle mesh slicing](https://pessoal.dainf.ct.utfpr.edu.br/rminetto/projects/slicing/)<br>Minetto 等（2017）· Computer-Aided Design<br>作者页 · [10.1016/j.cad.2017.07.001](https://doi.org/10.1016/j.cad.2017.07.001) | 利用三角形与一组平行平面的关系组织求交，给出与输出线段数量有关的复杂度。 | 平行扫描和提前筛选已有先例。可检验的是按地层与 GPU 增量维护偏差。另见更正 E01。 |
| **B02**　相邻<br>3.1<br>拓扑切片 | [TSlicer: An optimal topology-based slicing algorithm for Z-monotone 3D meshes](https://www.sciencedirect.com/science/article/pii/S0097849325002134)<br>da Silva 等（2025）· Computers & Graphics<br>出版摘要 · [10.1016/j.cag.2025.104372](https://doi.org/10.1016/j.cag.2025.104372) | 用显式网格邻接信息对面沿 Z 方向单调的多面体做切片，目标为多边形轮廓。 | 核对面单调、实体边界等条件。保留开放面和不连续断层作为反例。 |
| **B03**　重点<br>3.1<br>最坏场景 | [Minimizing worst-case and average-case makespan over scenarios](https://research.vu.nl/ws/files/282070804/Minimizing_worst-case_and_average-case_makespan_over_scenarios.pdf)<br>Feuerstein 等（2017）· Journal of Scheduling<br>原文 · [10.1007/s10951-016-0484-y](https://doi.org/10.1007/s10951-016-0484-y) | 多个场景分别激活任务子集，研究一次指派在不同场景下的最坏或累计完成时间。 | 最接近第三章的目标函数先例。绝对最大负载与超平均偏差的目标不同，需对照两者在同一组状态上的结果。 |
| **B04**　重点<br>3.1<br>场景调度 | [Online Makespan Scheduling Under Scenarios](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ESA.2025.27)<br>Ergen（2025）· 33rd Annual European Symposium on Algorithms (ESA 2025)<br>会议 · [10.4230/LIPIcs.ESA.2025.27](https://doi.org/10.4230/LIPIcs.ESA.2025.27) | 分析相同机器下任务在线到达、各场景包含不同任务子集时的调度。 | 引用场景建模。文中的在线到达并不等于网格已知、用户改变状态，竞争比不能移植。 |
| **B05**　重点<br>3.2<br>多约束图划分 | [Parallel static and dynamic multi‐constraint graph partitioning](https://doi.org/10.1002/cpe.605)<br>Schloegel 等（2002）· Concurrency and Computation: Practice and Experience<br>出版摘要 · [10.1002/cpe.605](https://doi.org/10.1002/cpe.605) | 研究多阶段计算中的静态及动态多约束图划分，并关注恢复平衡时的数据重分布。 | 将采样剖切位置与显隐状态作为权重维度，建立多约束图划分基线。 |
| **B06**　重点<br>3.2<br>贪心再平衡 | [High-Quality Multi-Constraint Hypergraph Partitioning via Greedy Rebalancing](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ESA.2026.12)<br>Maas（2026）· 34th Annual European Symposium on Algorithms (ESA 2026)<br>会议 · [10.4230/LIPIcs.ESA.2026.12](https://doi.org/10.4230/LIPIcs.ESA.2026.12) | 多约束超图划分中，通过贪心局部搜索恢复负载平衡并控制超边连通性。 | 局部移动和再平衡本身已有研究。比较通用再平衡与仅从当前最差状态生成候选的差异。 |
| **B07**　对照<br>3.2 / 4.2<br>后排序再平衡 | [An Effective Load Balancing Scheme for 3D Texture-Based Sort-Last Parallel Volume Rendering on GPU Clusters](https://www.jstage.jst.go.jp/article/transinf/E91.D/3/E91.D_3_846/_pdf)<br>Lee 等（2008）· IEICE Transactions on Information and Systems<br>出版节选 · [10.1093/ietisy/e91-d.3.846](https://doi.org/10.1093/ietisy/e91-d.3.846) | 用八叉树、并行 BSP 和聚类实现体绘制中的空区跳过、负载调整及有序合成，处理传递函数变化。 | 视为交互改变有效工作集的先例。以组显隐替代传递函数变化做机制对比，避免等同体采样成本。 |
| **B08**　对照<br>3.2<br>多卡几何拆分 | [Automatic Data Parallel Rendering using ANARI Auto-Splitting](https://arxiv.org/abs/2612.06267)<br>Zellmann 等（2026）· arXiv 2612.06267<br>预印本 · [arXiv:2612.06267](https://arxiv.org/abs/2612.06267) | ANARI 后端自动拆分场景对象，原文讨论沿最长轴中点拆分及按图元数量轮转分配。 | 提供可实现的等图元、空间中分基线。主要目标包括显存扩展，按预印本单列。 |

### C　后排序合成、图块传输与帧间复用

| 编号与用途 | 文献与来源 | 论文研究内容 | 用于本论文时的限制与建议 |
|---|---|---|---|
| **C01**　基础<br>4.1<br>并行绘制分类 | [A sorting classification of parallel rendering](https://www.cs.cmu.edu/afs/cs/academic/class/15869-f11/www/readings/molnar94_sorting.pdf)<br>Molnar 等（1994）· IEEE Computer Graphics and Applications<br>原文 · [10.1109/38.291528](https://doi.org/10.1109/38.291528) | 按图元重新分配在流水线中的位置区分 sort-first、sort-middle 和 sort-last。 | 界定本文按几何划分、按像素深度合成的后排序路径。 |
| **C02**　对照<br>4.1<br>直接发送 | [Direct Send Compositing for Parallel Sort-Last Rendering](https://doi.org/10.2312/EGPGV/EGPGV07/029-036)<br>Eilemann 等（2007）· Eurographics Symposium on Parallel Graphics and Visualization<br>会议 · [10.2312/EGPGV/EGPGV07/029-036](https://doi.org/10.2312/EGPGV/EGPGV07/029-036) | 把局部图的不同区域直接送往负责该区域合成的节点，覆盖多边形深度合成和体数据混合。 | 多目标 Direct Send 与全部回传单一主卡是两种拓扑。分开命名与计时，不能把后者当成完整复现。 |
| **C03**　重点<br>4.1<br>区域筛选 | [Fast Compositing for Cluster-Parallel Rendering](https://www.ifi.uzh.ch/dam/jcr%3A00000000-33ed-6c14-0000-00002b84a56c/FastCompositing.pdf)<br>Makhinya 等（2010）· Eurographics Symposium on Parallel Graphics and Visualization<br>原文 · [10.2312/EGPGV/EGPGV10/111-120](https://doi.org/10.2312/EGPGV/EGPGV10/111-120) | 比较区域检测、像素表示、读回和压缩对合成性能的影响，部分方案使用有损表示。 | 固定分区对照全图、有效外接矩形、分块掩码。像素一致性主实验只保留无损方案。 |
| **C04**　重点<br>4.1<br>活动像素压缩 | [GPU-based Image Compression for Efficient Compositing in Distributed Rendering Applications](https://www.kennethmoreland.com/scalable-rendering/icet-gpu-compression.pdf)<br>Lipinksi 等（2021）· 2021 IEEE 11th Symposium on Large Data Analysis and Visualization (LDAV)<br>原文 · [10.1109/ldav53230.2021.00012](https://doi.org/10.1109/ldav53230.2021.00012) | 在 GPU 上实现 IceT Active Pixel 图像压缩，利用深度和颜色信息编码活动区与空区。 | 单帧空间稀疏是强对照。单独检查当前非空但跨帧未变、上帧非空而本帧变空两类图块。 |
| **C05**　重点<br>4.1<br>冗余图块 | [Rendering Elimination: Early Discard of Redundant Tiles in the Graphics Pipeline](https://arxiv.org/abs/1807.09449)<br>Anglada 等（2019）· 2019 IEEE International Symposium on High Performance Computer Architecture (HPCA)<br>作者稿 · [10.1109/hpca.2019.00014](https://doi.org/10.1109/hpca.2019.00014) | 用图块输入签名识别相邻帧会产生相同结果的屏幕块，在光栅化前消除重复工作。 | 应区分提前跳过绘制和完整绘制后少传结果。软件可实现逐块精确比较，以相同输出测额外检测成本。 |
| **C06**　重点<br>4.1 / 4.2<br>动态区域合成 | [Dynamically Scheduled Region-Based Image Compositing](https://diglib.eg.org/items/821dbb47-d232-491d-8834-9f2b459072c9)<br>Grosset 等（2016）· Eurographics Symposium on Parallel Graphics and Visualization<br>会议 · [10.2312/pgv.20161184](https://doi.org/10.2312/pgv.20161184) | 在后排序体绘制中根据区域贡献和各节点就绪时间安排交换，局部结果到达后逐步合成。 | 直接挑战“按区域动态合成”的宽泛说法。该文关注同帧就绪时序，本文需测跨帧缓存何时过期和何时补传。 |
| **C07**　重点<br>4.1 / 4.2<br>分布式帧缓冲 | [Scalable Ray Tracing Using the Distributed FrameBuffer](https://www.willusher.io/publications/dfb/)<br>Usher 等（2019）· Computer Graphics Forum<br>作者稿 · [10.1111/cgf.13702](https://doi.org/10.1111/cgf.13702) | Distributed FrameBuffer 提供异步图块处理，渲染工作分布可以与图块合成归属分离。 | 独立设置任务执行卡、合成卡已有先例。重点验证改派后最终画面未变而分卡缓存已过期的状态。 |
| **C08**　相邻<br>4.1<br>帧间相干性 | [A GPU‐based Approach for Massive Model Rendering with Frame‐to‐Frame Coherence](https://diglib.eg.org/items/bf116f87-2907-4fd4-89ff-b67b5fcae32a)<br>Peng 等（2012）· Computer Graphics Forum<br>期刊库 · [10.1111/j.1467-8659.2012.03018.x](https://doi.org/10.1111/j.1467-8659.2012.03018.x) | 利用相邻帧的相干性减少大模型外存渲染时 CPU 与 GPU 之间的数据交换。 | 可借鉴连续与突变轨迹。几何传输和局部颜色、深度图交换需要分别计量。 |
| **C09**　相邻<br>4.1<br>体深度图 | [Parallel Compositing of Volumetric Depth Images for Interactive Visualization of Distributed Volumes at High Frame Rates](https://arxiv.org/abs/2206.14503)<br>Gupta 等（2023）· Eurographics Symposium on Parallel Graphics and Visualization<br>会议 · [10.2312/pgv.20231082](https://doi.org/10.2312/pgv.20231082) | 对分布式体数据生成并合成与视角相关的体深度图，支持随后交互浏览。 | 说明缓存中间表示的代价。其体数据近似表示无法直接作为不透明表面像素一致性基线。 |
| **C10**　相邻<br>4.1<br>非凸域合成 | [A Transparent and Efficient Extension of IceT for Parallel Compositing on Non-Convex Volume Domain Decompositions](https://publications.mpi-cbg.de/Hempel_2025_9004.pdf)<br>Hempel 等（2025）· Eurographics Symposium on Parallel Graphics and Visualization<br>会议 · [10.2312/pgv.20251151](https://doi.org/10.2312/pgv.20251151) | 针对非凸体分区下透明混合顺序问题，用分层图像扩展 IceT 的并行合成。 | 说明透明渲染需要额外状态。若保留单层深度方案，应限定不透明表面。 |
| **C11**　相邻<br>4.1<br>近似合成 | [Approximate Puzzlepiece Compositing](https://www.willusher.io/publications/apc-pvis25/)<br>Huang 等（2025）· IEEE Transactions on Visualization and Computer Graphics<br>作者页 · [10.1109/tvcg.2025.3567124](https://doi.org/10.1109/tvcg.2025.3567124) | 以矩方法处理边界交错的分区，控制分布式体绘制的合成通信规模。 | 若以后扩展到透明地层，需要额外画质指标。当前精确深度合成不以该文的近似画质为基准。 |

### D　多 GPU 任务调度、通信和重划分

| 编号与用途 | 文献与来源 | 论文研究内容 | 用于本论文时的限制与建议 |
|---|---|---|---|
| **D01**　重点<br>4.2<br>绘制与合成联合调度 | [CHOPIN: Scalable Graphics Rendering in Multi-GPU Systems via Parallel Image Composition](https://ericrxw.github.io/xiaoweiren/docs/HPCA2021/CHOPIN-HPCA2021.pdf)<br>Ren 等（2021）· 2021 IEEE International Symposium on High-Performance Computer Architecture (HPCA)<br>原文 · [10.1109/hpca51647.2021.00065](https://doi.org/10.1109/hpca51647.2021.00065) | CHOPIN 同时安排绘制命令与图像合成，面向多 GPU 负载失衡和互连拥塞，采用架构仿真与游戏轨迹。 | 设立绘制时间加合成代价的对照。新问题是改派带来的新增图块并集及未来补传，不把仿真加速比当作 V100S 目标。 |
| **D02**　重点<br>4.2<br>动态工作包 | [Dynamic Work Packages in Parallel Rendering](https://www.ifi.uzh.ch/dam/jcr%3A462ebf31-b980-429c-97a9-32e4edf117c8/DynamicWorkPackages.pdf)<br>Steiner 等（2016）· Eurographics Symposium on Parallel Graphics and Visualization<br>原文 · [10.2312/pgv.20161185](https://doi.org/10.2312/pgv.20161185) | 节点从集中队列领取任务，动态亲和关系兼顾局部性，可用于前排序或后排序。 | 实现固定大小任务包加空闲领取，并在相同簇大小下增加亲和性，观察因调用变多而抵消的收益。 |
| **D03**　重点<br>3.2 / 4.2<br>通信与迁移 | [A repartitioning hypergraph model for dynamic load balancing](https://www.sciencedirect.com/science/article/pii/S0743731509000847)<br>Catalyurek 等（2009）· Journal of Parallel and Distributed Computing<br>出版摘要 · [10.1016/j.jpdc.2009.04.011](https://doi.org/10.1016/j.jpdc.2009.04.011) | 以超图重划分同时建模应用通信量与迁移数据成本。 | 一个块可由多个网格簇共同触发。与按簇求和对比时要保证候选改派集合相同，并单列旧缓存失效成本。 |
| **D04**　对照<br>4.2<br>中文并行绘制 | [面向复杂城市场景的Sort-First并行绘制系统中负载平衡与性能分析](https://www.dqxxkx.cn/CN/10.3724/SP.J.1047.2014.00376)<br>邵华、江南、胡斌、朱进（2014）· 地球信息科学学报<br>期刊 · [10.3724/SP.J.1047.2014.00376](https://doi.org/10.3724/SP.J.1047.2014.00376) | 在复杂城市场景的前排序集群中分析显示规模和传输影响，以绘制时间加传输时间反馈调节分区。 | 可移植时间反馈规则作对照。前排序的屏幕分区与后排序的局部图合成开销不同。 |
| **D05**　对照<br>4.2<br>像素级调度 | [gVulkan: Scalable GPU Pooling for Pixel-Grained Rendering in Ray Tracing](https://www.usenix.org/conference/atc24/presentation/gu-yicheng)<br>Gu 等（2024）· 2024 USENIX Annual Technical Conference (USENIX ATC 24)<br>会议 · [原页](https://www.usenix.org/conference/atc24/presentation/gu-yicheng) | gVulkan 通过 Vulkan 光追调用转发和分帧渲染，在多个 GPU 间按像素粒度动态平衡。 | 适合作为屏幕分块替代路线。借鉴粒度实验，光追与云端转发的计时不能与本地三角网直接横比。 |
| **D06**　对照<br>4.2<br>异构双卡 | [Dynamic load balancing for real-time multiview path tracing on multi-GPU architectures](https://www.sciencedirect.com/science/article/pii/S2096579622000882)<br>Leria 等（2025）· Virtual Reality & Intelligent Hardware<br>出版摘要 · [10.1016/j.vrih.2022.08.013](https://doi.org/10.1016/j.vrih.2022.08.013) | 对多视图路径追踪动态分配计算，对比均匀工作量分配，实验包含异构双卡。 | 借鉴均分与动态分配对照。区分多视图与单视图，按正式期刊卷年 2025 收录。 |
| **D07**　相邻<br>4.2<br>显存与驻留 | [Out-of-core aware multi-GPU rendering for large-scale scene visualization](https://www.space-coe.eu/files/1-s2.0-S0167739X25004030-main.pdf)<br>Jaros 等（2026）· Future Generation Computer Systems<br>原文 · [10.1016/j.future.2025.108109](https://doi.org/10.1016/j.future.2025.108109) | 分析内存访问模式，在主存和多 GPU 间分配或复制大场景数据，面向超显存路径追踪。 | 先判断每卡能否驻留完整模型。若均能驻留，改派应按绘制列表变化和图像回传计费。按 2026 年卷期收录。 |
| **D08**　相邻<br>3.2 / 4.2<br>混合并行 | [Hybrid Image-/Data-Parallel Rendering Using Island Parallelism](https://cs.bilkent.edu.tr/~gudukbay/publications/papers/conf_papers/Zellmann_Et_Al_LDAV_2022.pdf)<br>Zellmann 等（2022）· 2022 IEEE 12th Symposium on Large Data Analysis and Visualization (LDAV)<br>原文 · [10.1109/ldav57265.2022.9966396](https://doi.org/10.1109/ldav57265.2022.9966396) | 以分组方式组合图像并行和数据并行，在多种基于射线的渲染器上研究可扩展性。 | 可设计两组双卡的探索性对照，检查复制、数据拆分与合成的取舍。 |
| **D09**　相邻<br>4.2<br>对象成组 | [OO-VR: NUMA Friendly Object-Oriented VR Rendering Framework For Future NUMA-Based Multi-GPU Systems](https://arxiv.org/abs/2001.03537)<br>Xie 等（2019）· Proceedings of the 46th International Symposium on Computer Architecture<br>作者稿 · [10.1145/3307650.3322247](https://doi.org/10.1145/3307650.3322247) | OO-VR 按对象间纹理共享成组，在 NUMA 多 GPU 仿真系统中安排批次分配和硬件合成。 | 已有依据共享程度成组的思路。本文应明确共享对象是本轮需回传的屏幕块，且与历史失效集合联动。 |
| **D10**　对照<br>4.2<br>树形合成 | [mSwap: a large-scale image-compositing method with optimal m-ary tree](https://link.springer.com/article/10.1186/s42774-020-00056-5)<br>Hou 等（2021）· Advances in Aerodynamics<br>出版原文 · [10.1186/s42774-020-00056-5](https://doi.org/10.1186/s42774-020-00056-5) | mSwap 以进程分组和多叉树组织图像合成，降低通信开销。 | 四卡可比较集中式、两两合并后归并。树形合成是缩小规模的对照，不能声称已复现大规模实验。 |

### E　更正记录

| 编号与用途 | 文献与来源 | 论文研究内容 | 用于本论文时的限制与建议 |
|---|---|---|---|
| **E01**　更正<br>3.1<br>更正记录 | [Corrigendum to “An optimal algorithm for 3D triangle mesh slicing” \[Comput. Aided Des. 97 (2017)\]](https://www.sciencedirect.com/science/article/abs/pii/S0010448518300356)<br>Minetto 等（2018）· Computer-Aided Design<br>书目 · [10.1016/j.cad.2018.01.002](https://doi.org/10.1016/j.cad.2018.01.002) | 与 B01 同题的正式更正，单独保留 DOI。公开记录未能确认更正正文的范围。 | 不要由更正标题推断原算法错误。引用复杂度或伪代码前应并读原文与更正。 |

## 四　建议的最小实验组合

| 先后 | 固定条件 | 只改变一项 | 记录 |
|---|---|---|---|
| 1 | 单卡、同一网格和视点、同一可见结果 | 全部提交后片元裁剪，或先剔除网格簇再裁剪 | 提交图元、实际绘制时间、候选筛选时间。判断第三章代价模型应该计哪些工作 |
| 2 | 同样的网格簇、同样的显隐和剖切轨迹 | 分层轮转、多约束划分、最差状态调整 | 各卡时间、交互首帧、P95、命令数、预处理时间 |
| 3 | 固定改派序列和任务归属 | 完整回传、空区压缩、即时刷新、延迟刷新 | 逐像素错误数、字节、检测打包、回传、合成时间 |
| 4 | 相同的候选集合和回传协议 | 仅计算、逐簇通信量、图块并集、加补传估计 | 改派次数、最大补传、整段时间和 P95/P99，单列最后补齐成本 |

先运行单卡、双卡及四卡的同输出样例。记录逐对传输和三路并发回传实测值。按场景和完整交互轨迹留出验证集，固定分辨率、着色器、LOD、模型副本策略和帧时边界。仅测到主卡成图时，指标写作“渲染响应时间”。算法判断以独立轨迹为单位，避免把同一段拖动的连续帧当成独立样本。
