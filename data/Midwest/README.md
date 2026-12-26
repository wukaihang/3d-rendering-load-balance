# Midwest 区域地形

2026-12-26 取自 [Mapzen Terrain Tiles / Skadi](https://registry.opendata.aws/terrain-tiles/)，[首块示例](https://s3.amazonaws.com/elevation-tiles-prod/skadi/N35/N35W090.hgt.gz)。采用 N35–N48、W090–W098 共 126 个互不覆盖的一度格网。名称为实验分区代号，不代表行政边界。S3 对象无统一语义版本，使用当日快照，[逐文件清单](manifest.csv) 锁定 URL、压缩文件 SHA-256、面数、紧凑字节与高程范围。

依据[发布方分源许可和署名说明](https://github.com/tilezen/joerd/blob/master/docs/attribution.md)，美国 3DEP 为公有领域，全球补充源按原说明使用。United States 3DEP, GMTED2010 and SRTM terrain data courtesy of the U.S. Geological Survey. Mapzen. ETOPO1 courtesy of NOAA. 边境格网可能涉及加拿大数据，Contains information licensed under the Open Government Licence – Canada. 未对每个采样点判定原始供数机构，派生几何不随仓库分发。

用 [models.py](../../src/reset/models.py) 下载和验算，[replay.py](../../src/reset/replay.py) 读取 HGT 大端有符号 16 位高程（米），翻转为南到北的行序，检查 3601² 点均有效，每格存局部索引与四角 FP32 高程，沿西南到东北对角线分为两面。每块独立局部坐标，未做跨区投影或接缝校正。共 3,265,920,000 面、32,659,200,000 B。第三章 [tile.py](../../src/reset/tile.py) 单块对照另做高程及分组映射。重新执行见[复算说明](../../docs/方案重设-7016cf8/README.md)。
