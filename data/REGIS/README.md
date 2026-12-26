# REGIS II 水文地质模型

来源为荷兰地质调查局 Geological Survey of the Netherlands, part of TNO。感谢 [DINOloket](https://www.dinoloket.nl/en/regis-ii-the-hydrogeological-model) 提供数据。

- [原始 NetCDF 文件](https://www.dinodata.nl/opendap/REGIS/REGIS.nc) 取自 [TNO OPeNDAP](https://www.dinodata.nl/opendap/REGIS/REGIS.nc.html)。文件内标识为 REGIS v02r2s3，发布日期为 2024-12-19，ID 为 `7fd8576c-b6c0-4b13-a743-7a0c47df4b29`。元数据中的 license 字段原文为 `cc-by-`。
- 此次下载保存在本目录的 `REGIS.nc`，共 963,624,204 字节。大文件按仓库数据惯例不纳入 Git。SHA-256 为 `cb768d6d6d8313052f661fa73e919440dec5e99c6220f29d12a3a5e2cd0792cd`。
- 坐标为 EPSG:28992，平面间距 100 m，高程相对于 NAP，米制向上为正。只读取顶界面的 `top`，每格四角均有效才连接，沿同一对角线剖分。不插值填洞，不拼接底界面，不复制模型。渲染用的三角网是本项目的派生表示。
- [复算说明](../../docs/方案重设-7016cf8/复算.md) 和 [下载、校验、导出程序](../../src/reset/regis.py) 记录了实验口径。原始文件来自公开下载服务，未来版本更新时需要重新核对文件与层表。

2026-12-26 复评时取得，本次在同日复核本地文件长度与 SHA-256，均匹配，未重复下载。按上述脚本导出[逐层统计](layers.csv)和 83,769,368 个有效格，167,538,736 面，紧凑表示 1,675,387,360 B。文件许可标识不完整，保留来源和署名，不推定具体 CC BY 版本。[新回放分块](../../src/reset/replay.py) 按导出顺序切分，主机端和卡端均使用每格 20 B。
