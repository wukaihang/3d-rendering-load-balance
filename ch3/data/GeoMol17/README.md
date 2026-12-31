# GeoMol17 瑞士磨拉石盆地界面窗口

数据源为瑞士联邦地形局 Federal Office of Topography swisstopo 的 [GeoMol17 三维地质模型](https://www.swisstopo.admin.ch/en/3d-geology)及其公开高程栅格（©swisstopo）。本项目用这些栅格生成三角化的界面窗口。原始数据与使用条件以 [swisstopo 发布条款](https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices)和各产品元数据为准。这里不分发 GeoTIFF、原始压缩包或派生几何文件。

## 选取与编码

- [目录](catalog.csv)含 11 个界面的 STAC 集合 ID、名称、更新时间、压缩包 URL、SHA-256、尺寸及 world file 的网格参数。可将集合 ID 代入[元数据示例](https://data.geo.admin.ch/api/stac/v1/collections/ch.swisstopo.geologie-geomol_hoehe_basis_kaenozoikum/items)的集合路径核验。校验值为 STAC 的 SHA-256 多重哈希去掉标识头后所得的 64 位十六进制串。
- 要求间距为 10 m，行向南、列向东，左上采样中心与新生界底界的 (2485410.23922, 1297524.83672) 匹配，容差 0.0001 m。Keuper 和 Kreide 间距 100 m，OMM 和 USM 原点不同，未重采样。其余 7 个原生界面见[实际输入](sources.csv)。窗口起始列 10059、行 8128，编号从零开始。格点数为 2800×3250，左下采样中心为 (2586000.23922, 1183754.83672)，坐标系 EPSG:2056。
- 读取 TIFF 的主图，核对方向、采样间距、原点与无效值标记。部分库会提示无法将文本形式的 GDAL_NODATA 转成精确的 float32。程序直接核对其数值小于 −10³⁰，剔除非有限值与不大于 −10³⁰ 的值，再检查全部有效高程的绝对值小于 20,000 m。无效点不插值。翻转行序使 y 向北，按行、层、列遍历。一个单元四角都有效才记录。图层次序、有效点和有效四边形数、原始高程区间见[层表](layers.csv)。
- 采用统一的三轴比例因子 10，格距由 10 m 转成绘制器的 100 单位，垂直方向不作额外夸张。阈值使用与荷兰脚本一致的编码坐标映射。该映射没有把瑞士窗口的高程上下界重新拉伸到脚本范围。63,621,082 个格网单元，每格 20 字节，对应 127,242,164 个三角形。几何与层表分别核对[冻结校验值](geometry.sha256)。

## 从 `ch3/` 目录重建

```bash
python3 -m pip install -r requirements.txt
python3 src/datasets/major_geomol.py /tmp/geomol-archives /tmp/geomol-cells --fetch
(cd /tmp/geomol-cells && sha256sum -c geometry.sha256)
bash experiments/baseline.sh geo /tmp/geomol-cells /tmp/new-geo-run
```

已有压缩包时将其放在第一个参数目录并去掉 `--fetch`。输出目录需为新路径。7 份 ZIP 合计约 3.92 GB，逐份解码时同一成员及其主图可能同时驻留内存。保留校验失败的外部版本并另行建档，不能用变更后的输入冒充同一批实验。

## 新窗口 G1 和 G2

正式验证与历史窗口 G0 共用这七份 ZIP。G1 的起始列、行为 6059、9628，G2 为 14059、6628，尺寸均为 2800×3250。运行完整验证时由[实验入口](../../experiments/README.md)在锁定预测后导出。单独复查时，可从 `ch3/` 目录执行以下命令。

```bash
rasters=/path/to/geomol-archives
out=$(mktemp -d)
python3 -B experiments/check_windows.py "$rasters" data/GeoMol17/留出窗口预检.csv
for window in G1 G2
do
  python3 -B src/datasets/major_geomol.py "$rasters" "$out/$window" \
    --window "$window" --preflight data/GeoMol17/留出窗口预检.csv
  manifest="$PWD/results/validation/windows/$window/geometry.sha256"
  (cd "$out/$window" && sha256sum -c "$manifest")
done
```

[预检表](留出窗口预检.csv)记录每个窗口各层的原点、有效点数和原始高度摘要。实际几何及层表的指纹分别见 [G1](../../results/validation/windows/G1/geometry.sha256) 与 [G2](../../results/validation/windows/G2/geometry.sha256)。
