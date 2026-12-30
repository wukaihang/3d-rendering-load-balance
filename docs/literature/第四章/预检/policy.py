"""帧分派的纯函数原型。单位 ms。调用方只在成功完成后提交 next_state。"""
from dataclasses import dataclass
from math import isfinite

FIXED = {"fixed2": 2, "fixed4": 4, "fixed8": 8}


@dataclass(frozen=True)
class Device:
    gpu: int
    wait: float       # 预计等待至可以执行
    update: float     # 已有完整候选表时的单帧查询
    redraw: float     # 几何已驻留时，无需表的完整绘制
    build: float      # 重建并交付首帧，包含该帧的计算
    room: bool = True  # 能否预留新表，含迁移提交前的双份占用
    copy_extra: float | None = None  # 相对 wait+update 的增量，含源端与链路争用

    def __post_init__(self):
        if self.gpu < 0 or not isfinite(self.wait) or self.wait < 0:
            raise ValueError("设备号或预计等待时间无效")
        if not all(isfinite(x) and x > 0 for x in (self.update, self.redraw, self.build)):
            raise ValueError("服务时间应是正的有限值")
        if self.copy_extra is not None and (not isfinite(self.copy_extra) or self.copy_extra < 0):
            raise ValueError("复制增量应是非负有限值")


@dataclass(frozen=True)
class State:
    epoch: int         # 会话内的视图代次，变更视图或重置时递增
    owner: int | None
    target: int | None = None
    credit: float = 0.0


@dataclass(frozen=True)
class Action:
    mode: str
    gpu: int
    finish: float      # 距当前决策时刻的预计完成时间


@dataclass(frozen=True)
class Decision:
    action: Action
    next_state: State
    increment: float = 0.0
    threshold: float | None = None
    deadline_guard: bool = False


def earliest(actions):
    # 稳定同分规则优先保留原状态，迁移同价时优先重建。
    priority = {"reuse": 0, "redraw": 1, "build": 2, "copy": 3}
    return min(actions, key=lambda a: (a.finish, priority[a.mode], a.gpu))


def cold_start(state, epoch, devices, slack, admission):
    """建表前的重绘不产生有效表。只有同代次无表状态才会累计延后成本。"""
    builds = [Action("build", d.gpu, d.wait + d.build) for d in devices if d.room]
    direct = earliest(Action("redraw", d.gpu, d.wait + d.redraw) for d in devices)
    if not builds or admission == "direct":
        return Decision(direct, State(epoch, None))
    first = earliest(builds)
    install = Decision(first, State(epoch, first.gpu))
    if admission == "immediate" or first.finish <= slack:
        return install
    if admission == "recover" and direct.finish > slack:
        return install
    if admission == "bounded":
        # 只累计尚未建表的代价。表未落卡，允许各帧选择不同设备。
        target = next(d for d in devices if d.gpu == first.gpu)
        warm = target.wait + target.update
        threshold = max(0.0, first.finish - warm)
        increment = max(0.0, direct.finish - warm)
        previous = state.credit if state.epoch == epoch else 0
        if previous + increment >= threshold:
            return install
        return Decision(direct, State(epoch, None, None, previous + increment), increment, threshold)
    return Decision(direct, State(epoch, None))


def choose(state, epoch, devices, slack, policy="credit", *, admission="immediate"):
    """devices 只含几何就绪且有输出工作区的卡。调度器另行处理不可执行请求。"""
    if policy not in {"pin", "move", "greedy", "credit", "rebuild_only", "rescue", "guarded", "stay", *FIXED}:
        raise ValueError("未知策略")
    if admission not in {"immediate", "delay", "bounded", "recover", "direct"}:
        raise ValueError("未知建表策略")
    if epoch < state.epoch or state.credit < 0 or not isfinite(state.credit) or not isfinite(slack):
        raise ValueError("无效代次、累计量或时限")
    by_id = {d.gpu: d for d in devices}
    if not by_id or len(by_id) != len(devices):
        raise ValueError("需要至少一张可执行设备，设备号应唯一")
    owner = state.owner if epoch == state.epoch else None
    if owner is None:
        return cold_start(state, epoch, devices, slack, admission)

    if owner not in by_id:
        raise ValueError("原卡状态丢失，先显式作废后再派发")
    current = by_id[owner]
    home = Action("reuse", owner, current.wait + current.update)
    if policy == "pin" or (policy in {"rescue", "guarded"} and home.finish <= slack):
        return Decision(home, State(epoch, owner))

    stay = [home]
    migrations = []
    for d in devices:
        if d.gpu == owner:
            continue
        if policy not in {"move", "rebuild_only"}:
            stay.append(Action("redraw", d.gpu, d.wait + d.redraw))
        if d.room and policy != "stay":
            migrations.append(Action("build", d.gpu, d.wait + d.build))
            if policy != "rebuild_only" and d.copy_extra is not None:
                migrations.append(Action("copy", d.gpu, d.wait + d.update + d.copy_extra))
    best = earliest(stay)
    if policy in {"rescue", "guarded"} and earliest([best, *migrations]).finish > slack:
        return Decision(home, State(epoch, owner))
    if not migrations:
        return Decision(best, State(epoch, owner))
    if policy not in {"credit", "guarded", *FIXED}:
        a = earliest([best, *migrations])
        return Decision(a, State(epoch, a.gpu if a.mode in ("build", "copy") else owner))

    # 假定目标卡已有表，以其完成时间为参照。每帧只跟踪一张最有希望的目标卡。
    target = min({a.gpu for a in migrations},
                 key=lambda g: (by_id[g].wait + by_id[g].update, g))
    warm = by_id[target].wait + by_id[target].update
    move = earliest(a for a in migrations if a.gpu == target)
    threshold = max(0.0, move.finish - warm)
    increment = max(0.0, best.finish - warm)
    immediate = earliest(migrations)
    if immediate.finish < best.finish:
        return Decision(immediate, State(epoch, immediate.gpu))
    if increment == 0:
        return Decision(best, State(epoch, owner))
    if policy in FIXED:
        # 同一目标、同一时限约束，只数连续受益的帧数，作为成本累计的对照。
        threshold = FIXED[policy]
        increment = 1
    previous = state.credit if state.target == target else 0.0
    accumulated = previous + increment
    blocked = best.finish <= slack < move.finish
    if accumulated >= threshold and not blocked:
        return Decision(move, State(epoch, target), increment, threshold)
    saved = State(epoch, owner, target, min(accumulated, threshold))
    return Decision(best, saved, increment, threshold, blocked and accumulated >= threshold)
