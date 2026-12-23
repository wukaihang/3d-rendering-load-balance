# 固定方向剖切下的可见性与分片代价

这项 CPU 预实验为[近五年文献调研与研究方向取舍](../../文献综述/多租户地质云渲染近五年研究与选题.md)提供反例与量级。它不运行 GPU，不包含浏览器、GPU 上传、调度、独立解码、GPU 计时或互联网。四卡 M00 的原始统计另见[逐轮结果](../rtx4090-cloud-20261223/rounds.csv)。两个实验的数据源不同。

## 无模型核对

在仓库或复现包根目录执行，使用 Python 3 标准库。不要以优化模式关闭断言。

```bash
python3 outputs/geo-cloud-study-20261223/verify.py
python3 outputs/geo-cloud-study-20261223/summarize.py
```

第一项穷举长度 1 至 4、三种剖切坐标和三组对象的全部 7,380 条深度有序射线。以显式查询验证每个片元是否有某个获胜状态，再核对先在交错两片上局部筛选、合并后再筛的结果。共 132,840 组射线与参数、516,600 次查询。第二项从 `segments.csv` 生成同目录 `summary.csv`，先对同模型和同法向符号汇总计数再除。

## 用原始模型重跑

需要 Linux、Python 3、可编译 C++17 的 g++ 和 zlib 头文件与库。记录环境为 g++ 11.4、zlib 1.2.13、x86-64，禁用乘加融合。原始模型没有随包分发。获取和使用前请查阅 [RING 数据页](https://www.ring-team.org/data) 与 [swisstopo 的 swissJURA3D 说明](https://www.swisstopo.admin.ch/en/swissjura3d-en)。已有模型目录时跳过下载步骤。准备脚本内固定了归档版本、文件名和 SHA-256。R1 移除原包第 2、4 项，R2 使用 MA1 2026 年 3 月版。

```bash
data=$(mktemp -d)
python3 deploy/rtx4090/prepare.py R1 --data "$data"
python3 deploy/rtx4090/prepare.py R2 --data "$data"
bash outputs/geo-cloud-study-20261223/run.sh "$data"
```

运行脚本在临时目录给 `geometry.hpp` 插入采样钩子，标准输出的 `output` 行给出目录。将该目录的 `segments.csv` 与归档表比较。不同编译器浮点行为及 zlib 实现可能影响边界计数与压缩字节。脚本对线性判据与前缀逐项判据、两种四分片重合成以及每段 60 个查询的局部键和全局键做一致性检查。局部包按结构体字节计量，未逐包解码。对照的颜色增量与精确键增量回答不同问题。

## 列定义

- `eye_dot_normal` 以朝向观察者的单位向量点乘剖切法向。`fragments` 为未剖切的受覆盖样本数。`occupied_pixels` 为至少有一个片元的像素数。`segment` 从 0 开始，每段重置所有状态。`all_k2` 允许任意阈值。`range_k0` 到 `range_k2` 在归一化 [0.20,0.86] 区间分别可隐藏 0、1、2 组。`simple_k2` 由单调及持久前缀规则得到。
- `full_layers_B` 与 `range_k2_B` 分别为全局完整层和候选层压缩字节。每个非空像素有 8 字节位置与长度，每条记录有 8 字节首交键、4 字节剖切坐标与 4 字节组号。`delta_rgba_B` 用每段首帧 RGBA8 全图加每帧变更的 32 × 32 图块及 4 字节索引。末行截断，无变更按零计算。`mismatches` 是与同源全层比较的获胜键不一致次数。
- `contig` 与 `stripe` 分别表示连续四等分和 1,024 面条带轮换，每个分片均按全局三角形编号划分。`_0` 到 `_3` 为分片的未裁剪片元数量。`_k2` 为四个局部候选数总和。`_peak_over_mean` 为各段最大片元数之和除以四分之一总片元数。`_local_over_global` 以全局候选数为分母。
- 各分片 `_layers_B` 为单次局部候选包。`_keys_B` 逐帧对改变像素写 4 字节位置、8 字节局部键，背景变化也写入，初值为空。均用 zlib 1 级，压缩单位分别为分片段、分片帧。汇总的 `_oracle_B` 是逐分片逐段事后选小值之和，`_layers_win` 计局部候选包严格更小的分片段数。`_sign_shard_B` 按分片和法向符号各选一种全段合计更小的方案，仍为事后选择。`_sign_rule_B` 固定正向发层、负向发键，未训练。
- 原始状态来自 `outputs/geo-matrix-20261222/交互状态序列.csv`。W6 相反法向成对，不能把 600 帧视为 600 名独立使用者。该区间是在已知轨迹后选的，不代表预测性能。
