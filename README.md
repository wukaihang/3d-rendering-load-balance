# 多 GPU 剖切渲染与多租户容量实验

[实验方案、结果与论文裁决](docs/方案重设-7016cf8/README.md) · [复算说明与数据索引](docs/方案重设-7016cf8/复算.md) · [原始记录与统计表](results/reset/)

第三章验证固定正交投影下的剖切与显隐证书，测量跳过几何簇对光栅化和整段成图的影响。第四章用真实地层和地形块回放多租户脚本，测量全员达标容量。准入与借卡采用离线回放。保留所有对照、消融及失败轮。

## 复算

在仓库根目录执行，统计复算无需显卡和原始模型。CPU 反例需要支持 C++17 的 g++。

```bash
python3 -m pip install -r requirements.txt
bash scripts/check_cpu.sh
bash scripts/reset.sh stats
```

[实验入口](scripts/reset.sh) 默认把统计表写入新的临时目录。传入第二个参数可指定空目录。

## 真机重测

`bash scripts/reset.sh measure` 按清单下载并校验缺失的输入，导出紧凑几何后运行四卡实验。请先核对[环境与资源要求](docs/方案重设-7016cf8/复算.md)，全量输入需要约 111 GB 锁页主存。

- [REGIS II](data/REGIS/README.md)、[Rockies](data/Rockies/README.md)、[Plains](data/Plains/README.md)、[Midwest](data/Midwest/README.md) 提供数据来源和派生方式。[交互脚本](data/交互状态序列.csv) 保留 R2 的 W5、W6 操作模板，各 600 帧。
- [渲染基础代码](src/renderer/) 包含几何、证书、传输和弱摘要反例。
- [实验实现](src/reset/) 包含输入导出、成图、异步换入、放置策略、统计和联合回放。
