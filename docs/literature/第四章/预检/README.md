# CPU 预检复现

需要 Python 3.10 或更高版本，只使用标准库。归档生成环境为 macOS、Python 3.15.3。从仓库根目录进入第四章目录，再运行以下命令。

~~~sh
cd docs/literature/第四章
python3 -B 预检/verify.py
python3 -B 预检/verify.py --rerun
~~~

第一条命令核对 16 个源文件的 SHA-256、状态转移、交点、策略配对、请求和动作总数。第二条在临时目录重新生成 8 个文件，与归档逐字节比较。若换过 Python 版本或输入文件，先核查指纹、随机序列和浮点数格式。原始数据默认从仓库根目录下的 `results/` 读取。异地复现用 `--tables` 指向 `tables/validation`，用 `--e2` 指向 `validation/E2`。

## 单独运行或导出请求

下列命令在独立目录生成副本，最后一步附带导出 8 会话、1,440 次请求的 CSV。导出文件必须是新文件。相机参数和控制字段来自原始输入，截止时刻以毫秒计。

~~~sh
python3 -B 预检/screen.py --out 预检/复算
python3 -B 预检/probe.py --results 预检/复算
python3 -B 预检/sensitivity.py --results 预检/复算
python3 -B 预检/pressure.py --results 预检/复算
python3 -B 预检/rehearse.py --results 预检/复算 --export 预检/复算/八会话请求.csv
python3 -B 预检/verify.py --results 预检/复算
~~~

| 文件 | 用途 |
|---|---|
| [screen.py](screen.py) | E5 配置与最大片元数配对，输出 [conditions.csv](results/conditions.csv)、[summary.json](results/summary.json) |
| [policy.py](policy.py) | 调度纯函数，向调用方返回动作和成功后提交的新状态。时间单位为毫秒。 |
| [probe.py](probe.py) | 机制检查及 [48 个受控样例](results/probes.csv) |
| [rehearse.py](rehearse.py) | 输入读取、开环请求生成、离散事件回放，[常数联调](results/rehearsal.csv)和[输入指纹](results/inputs.json) |
| [sensitivity.py](sensitivity.py) | [启动相位、建表时机和成本误差](results/sensitivity.csv)及[历史计时指纹](results/timings.json) |
| [pressure.py](pressure.py) | 相同预热后注入独立背景作业，输出[独立压力测试](results/pressure.csv) |
| [verify.py](verify.py) | 校验输入、配对、动作和结果，可在临时目录中重跑 |

## 策略与字段

| 标记 | 含义 |
|---|---|
| `pin` | 每个新视图分派给预计最早建好表的卡，同视图保持原卡。 |
| `light`、`direct_pin` | 分别为 `finalC` 视图内固定驻留、每帧在预计最快设备用 `V` 全量绘制。后者全程没有表。 |
| `move` | 在原卡和目标卡重建间取预计最早完成者。纯函数支持传入复制成本，回放均未开启复制。 |
| `stay`、`greedy` | 前者只比较原卡与异卡代绘，后者加入迁移。当前回放中，两者经常因重绘比重建快而相同。 |
| `credit` | 有迁移即刻更快就立即执行，否则累计相对目标卡热执行多花的时间，到达迁移增量后再检查时限。 |
| `fixed2`、`fixed4`、`fixed8` | 同一目标连续产生正增量达指定帧数才迁移，保留即刻更快分支与时限保护。 |
| `rescue`、`guarded` | 原卡能按时完成或所有动作都迟到时，选择原卡。其余情形分别用 `greedy` 或 `credit`。 |
| `delay_`、`bounded_`、`recover_` | 只修改首次建表。依次为建表预计迟到就重绘、累计无表代价后强制补建、仅在重绘能挽救当前帧时才延后。 |

`first_builds` 是视图第一帧建表，`cold_redraws` 是无表直绘，`deferred_builds` 是视图内首次补建，`same_view_moves` 是已有表转移归属，`redraws` 是保留原表的代绘，`reuses` 是原卡复用。这六项加和为 `arrivals`。`initial` 统计视图开头的请求，`initial_late` 是其中迟到的请求。`card_changes` 统计相邻执行设备变化，也包含换视图与代绘返回。`worst_user_ontime_pct` 为最差用户准时率，`end_ms` 为排空时刻。

分析 `sensitivity.csv` 和 `pressure.csv` 时，主比较先选 `build_scale=1`。`0.75`、`1.25` 两档只覆盖一部分策略，按相同种子单独配对。`request_sha256` 校验同一输入，`pressure_sha256` 校验背景作业。`brief`、`medium`、`sustained` 为 3 ms 的固定占用 2、24、120 周期，`shuffled` 将 120 周期的到达相位随机化。`heavy`、`irregular` 为 12 ms 占用 120 周期的固定与随机相位。`idle` 没有背景占用。

## 使用限制

实际耗时来自历史隔离单卡样本或指定的反事实成本。所有输入都属于探索阶段，输出仅用于确定上机范围。各会话独立持表，背景任务到达前对策略不可见。容量不足和复制可行性已有纯函数分支及单例检查，事件回放的所有卡统一设为有足够空间，复制路径禁用。代码中没有 CUDA 调用。
