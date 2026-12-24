# 基于操作结果保持与容量边界的三维地质模型多租户云渲染方法研究

计算机专业硕士学位论文的实验代码与结果。对应学位论文的第三章（操作结果保持的按需渲染与传输）与第四章（容量边界与在线分片的多租户多 GPU 数据分配与调度）。**消融实验与对比实验暂未实现**，本仓库只包含两章方法本身与主实验。

## 目录结构

```
.
├── README.md              # 本说明
├── requirements.txt       # Python 依赖
├── src/                   # 源代码
│   ├── renderer/          # 共享软件光栅器（CUDA/C++）
│   ├── common/            # 会话渲染器、共享 IO、基础流模型
│   ├── chapter3/          # 第三章：操作结果保持的按需渲染与传输
│   ├── chapter4/          # 第四章：容量边界与在线分片
│   └── smoke.py           # 冒烟校验
├── scripts/               # 运行脚本
│   ├── smoke.sh           # 最小范围冒烟测试
│   └── run_main.sh        # 一键完整主实验
├── data/                  # 实验数据（真实文件）
│   ├── R1/  R2/           # 两套真实地质模型（GOCAD TSurf）
│   ├── 交互状态序列.csv    # 六类交互脚本
│   └── m00/               # 四卡容量预实验请求轨迹
├── results/               # 实验结果（CSV/JSON）
│   ├── ch3/               # 第三章主指标
│   └── ch4/               # 第四章主指标
└── docs/                  # 学位论文方案文档
```

## 方法与主指标

| 模块 | 章节/创新点 | 主指标 |
|---|---|---|
| `src/chapter3/predict.py` | 3-1 预渲染判定 | 图块三分类（必改/可复用/不确定）与可复用覆盖 |
| `src/chapter3/update_layer.py` | 3-2 方向保持版本化更新层 | 操作失败率、基础流/更新层字节、首次正确响应 |
| `src/chapter3/compare.py` | 3-2 编码对照 + C3-E5 消融 | 等字节/等保持率下的失败率与总字节（4:2:0/4:4:4/RGB 无损/稀疏无损流），去更新层/去持久/去方向约束的增益 |
| `src/chapter3/determine.py` | 3-1 判定对照 | 可复用分数与误复用（完整重画/ROI/简单历史交集 vs 3-1） |
| `src/chapter3/e2e.py` | 3.4 按需渲染与传输决策 | 端到端可复用分数 + 失败率 + 总字节 |
| `src/chapter4/capacity.py` | 4-1 容量模型 | 最差租户 P95、达标租户数、留出预测误差 |
| `src/chapter4/benefit.py` | 4-2 收益条件与相变 | ρ 条件、单/多卡排序预测、相变临界规模 |
| `src/chapter4/workpoint.py` + `online.py` | 4-3 在线分片与派发 | 12 租户最差 P95、XOR 三元组高阶相关 |
| `src/chapter4/baselines.py` | 4-3 在线对照 + 4-5/4-6 消融 | 固定等分/热度/亲和/完整窗口 vs 在线；热点移动/同步恢复/相位切换/租户离开下的静态 vs 在线；公平性 |

## 快速开始

环境：CUDA 13.2（`sm_89`）、g++ 11、Python 3.12、NumPy；数据已随仓库提供（`data/`）。

```bash
# 无 GPU 环境的可验证检查：C1 图块证书反例 + 第四章容量/在线复算
bash scripts/check_cpu.sh

# 阶段评估复核（纯 Python 断言）
PYTHONDONTWRITEBYTECODE=1 python3 docs/阶段评估-50981ea/recheck.py

# 冒烟测试（最小范围，需 GPU，约 3–5 分钟）
bash scripts/smoke.sh

# 完整主实验（R1 + R2，六类脚本，1080p/540p，含对比与消融；需 GPU）
bash scripts/run_main.sh
```

> 调整后的第三、四章研究主线与 P0–P3 实施计划见 [docs/阶段评估-50981ea/README.md](docs/阶段评估-50981ea/README.md)。

## 数据来源

- R1（Merlebach 矿区）：[RING](https://www.ring-team.org/data)，引用 Collon et al., *Computers & Geosciences*, 2015, 77:29–43。
- R2（swissJURA3D MA1）：[swisstopo](https://www.swisstopo.admin.ch/en/swissjura3d-en)，瑞士联邦地形局 OGD 条款。
- `data/m00/`：四卡 RTX 4090 真机容量预实验（2/3/4 卡、8 租户、2×28 GiB 合成高程断块）。

## 暂未实现

- 硬件编码对照：SCC（屏幕内容编码）、NVENC（硬件低延迟编码）——需外接编解码器，当前以确定性的 4:2:0/4:4:4/RGB 无损/稀疏无损流作同家族对照。
- 学习型/滚动负载预测、完整 DRF/max-min 公平调度器（当前以固定热度/亲和/完整窗口重放与最差租户公平比近似）。
