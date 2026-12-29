"""Panda 抓放和推块示范，支持笛卡尔增量和关节规划。"""
import numpy as np

from starVLA.simulation.maniskill import PICK, register_policy, register_solver


def waypoints(cube, goal):
    return [(cube, .14, 1, 35), (cube, .020, 1, 36), (cube, .020, -1, 24),
            (cube, .16, -1, 38), (goal, .16, -1, 48), (goal, .044, -1, 34),
            (goal, .044, 1, 22), (goal, .15, 1, 32)]


class Expert:
    """按物体初始位置生成笛卡尔轨迹，每次返回一段增量动作。"""
    def __init__(self, env, horizon):
        path = waypoints(env.cube.pose.sp.p.copy(), env.goal_site.pose.sp.p.copy())
        if getattr(env, "objective", None) == "lift":
            path = path[:4]
        # 每回合只展开一次目标位置与夹爪指令，增量仍根据最新观测计算。
        targets = [[*goal[:2], z, g] for goal, z, g, _ in path]
        self._targets = np.repeat(targets, [duration for *_, duration in path], axis=0)
        self.horizon = horizon

    def __call__(self, obs):
        steps = obs["step"] + np.arange(self.horizon)
        plan = self._targets[np.minimum(steps, len(self._targets)-1)]
        pos = obs["state"][-7:-4].copy()
        actions = np.zeros((self.horizon, 7), dtype=np.float32)
        actions[:, -1] = plan[:, 3]
        for action, target in zip(actions, plan[:, :3], strict=True):
            delta = np.maximum(-.055, np.minimum(.055, (target-pos)*.9))
            pos += delta * .17
            action[:3] = delta / .1
        return actions


def solve_feedback(env, seed, perturb):
    """专家可见方块位置。用 TCP 反馈和夹爪接触推进阶段，位置指令由物理引擎实际执行。"""
    from starVLA.simulation import maniskill as ms

    env.reset(seed=seed)
    robot = env.unwrapped
    cube, goal = robot.cube.pose.sp.p.copy(), robot.goal_site.pose.sp.p.copy()
    rng = np.random.default_rng(seed)
    speed = rng.uniform(.044, .059)
    offset = rng.uniform(-.018, .018, size=2) if perturb else np.zeros(2)

    def command(delta, grip):
        xyz = np.clip(.88 * delta, -speed, speed) / .1
        return np.array([*xyz, 0., 0., 0., grip], np.float32)

    phases = [
        ("approach", cube, .105, 1), ("lower", cube, .020, 1), ("close", cube, .020, -1),
        ("lift", cube, .139, -1), ("carry", goal, .139, -1), ("land", goal, .043, -1),
        ("open", goal, .043, 1), ("withdraw", goal, .155, 1),
    ]
    row = dict(seed=seed, xy=cube[:2].tolist(), speed=speed, offset=offset.tolist(), ends={})
    steps = 0
    for name, obj, z, grip in phases:
        target = np.array([*obj[:2], z])
        for t in range(80):
            x = ms.state(robot)
            delta = target - x[9:12]
            gap = x[7:9].mean()
            if name == "close":
                if t >= 5 and gap < .022 and bool(robot.agent.is_grasping(robot.cube).item()):
                    break
            elif name == "open":
                if t >= 5 and gap > .034:
                    break
            elif t > 0 and np.max(abs(delta)) < (.003 if name in ("land", "lower") else .008):
                break
            # 扰动直接作用于模拟器，结束后依靠真实反馈重新对准方块。
            if name == "approach" and t < 6:
                delta[:2] += offset
            cmd = command(delta, grip)
            env.step(cmd)
            steps += 1
            if steps > 274:
                return dict(row, ok=False, stuck=name, steps=steps)
        else:
            return dict(row, ok=False, stuck=name, steps=steps)
        row["ends"][name] = steps
    # 保留一个完整的终止动作窗口，避免只在策略开始撤手前形成最后一个训练样本。
    for _ in range(26):
        delta = target - ms.state(robot)[9:12]
        cmd = command(delta, 1)
        _, _, _, _, info = env.step(cmd)
        steps += 1
    return dict(row, ok=bool(info["success"].item()), steps=steps)


def cell(xy):
    """按 StarVLA-PickPlace-v1 重置的方块范围分成 4 × 4 个等面积区域。"""
    unit = (np.asarray(xy) - [-.065, -.105]) / [.130, .090]
    if unit.shape != (2,) or not np.all((unit >= -1e-5) & (unit <= 1.00001)):
        raise ValueError("方块位置超出本任务的重置范围")
    return tuple(np.clip(unit * 4, 0, 3).astype(int).tolist())


@register_solver("feedback")
class Feedback:
    """托盘任务专用的反馈专家。可按方块初始位置分层，独立于轨迹格式。"""

    def __init__(self, env, cfg):
        if (cfg["env_id"] != PICK or cfg["robot_type"] != "panda_wristcam"
                or cfg["actual_control"] != "pd_ee_delta_pose"):
            raise ValueError("feedback 需要 Panda 托盘任务和 pd_ee_delta_pose 控制器")
        self.per_cell = cfg.get("per_cell")
        self.counts = np.zeros((4, 4), int)
        if self.per_cell is not None:
            if self.per_cell < 1:
                raise ValueError("每个区域至少需要一条示范")
            cfg["episodes"] = self.per_cell * self.counts.size

    def __call__(self, rec, seed):
        rec.unwrapped.reset(seed=seed)
        key = cell(rec.unwrapped.cube.pose.sp.p[:2])
        if self.per_cell and self.counts[key] >= self.per_cell:
            return None
        row = solve_feedback(rec, seed, bool(self.counts[key] % 2))
        if cell(row["xy"]) != key:
            raise RuntimeError("相同种子的初始方块位置不一致")
        self.counts[key] += int(row["ok"])
        return row

    def metadata(self):
        return {"counts": self.counts.tolist()}


class JointExpert:
    """按当前场景的真实初始位姿离线生成关节轨迹。"""
    def __init__(self, env, horizon):
        import json
        import os
        import subprocess
        import sys
        from pathlib import Path

        self.horizon = horizon
        python = os.getenv("MANISKILL_PLANNER_PYTHON",
                           Path(sys.prefix).with_name("maniskill-planner")/"bin/python")
        request = dict(urdf=str(env.agent.urdf_path), dt=env.control_timestep,
                       base=env.agent.robot.pose.raw_pose[0].tolist(),
                       qpos=env.agent.robot.get_qpos()[0].tolist(),
                       rotation=env.agent.tcp.pose.sp.q.tolist(),
                       path=[[float(goal[0]), float(goal[1]), z, g]
                             for goal, z, g, _ in waypoints(env.cube.pose.sp.p, env.goal_site.pose.sp.p)])
        result = subprocess.run([python, "-I", str(Path(__file__).parents[1] / "tools" / "plan.py")],
                                input=json.dumps(request), text=True, stdout=subprocess.PIPE,
                                timeout=90, check=True)
        self.plan = np.asarray(json.loads(result.stdout.strip().splitlines()[-1]), dtype=np.float32)

    def __call__(self, obs):
        idx = np.arange(self.horizon) + obs["step"]
        return self.plan[np.minimum(idx, len(self.plan)-1)]


@register_policy("push")
class PushExpert:
    """原生 PushCube-v1 的笛卡尔推块示例，Panda 初始手腕朝下，目标位于 +X。"""

    def __init__(self, env, cfg):
        if cfg["env_id"] != "PushCube-v1" or cfg["robot_type"] != "panda" or cfg["actual_control"] != "pd_ee_delta_pose":
            raise ValueError("推块专家仅支持 Panda + PushCube-v1 + pd_ee_delta_pose")
        if cfg["control_hz"] != 50:
            raise ValueError("Panda 推块增量脚本按 50 Hz 设计，请使用匹配的控制频率")
        self.horizon = cfg["horizon"]
        self.position = env.obj.pose.sp.p.copy()
        self.goal = env.goal_region.pose.sp.p.copy()

    def __call__(self, obs):
        pos = obs["state"][-7:-4].copy()
        block = self.position
        actions = []
        for k in range(obs["step"], obs["step"]+self.horizon):
            x = block[0]-.075 if k < 65 else min(self.goal[0]-.035, block[0]-.075+.004*(k-65))
            target = np.array([x, block[1], .13 if k < 32 else .021])
            delta = np.clip(target-pos, -.052, .052)
            pos += delta*.17
            actions.append([*(delta/.1), 0, 0, 0, -1])
        return np.array(actions, dtype=np.float32)


@register_policy("pick")
def pick_expert(env, cfg):
    if cfg["env_id"] != PICK or cfg["actual_control"] not in ("pd_joint_pos", "pd_ee_delta_pose"):
        raise ValueError("抓放专家要求 StarVLA 抓放任务及对应的关节或笛卡尔控制")
    if cfg["actual_control"] == "pd_ee_delta_pose" and cfg["control_hz"] != 50:
        raise ValueError("Panda 抓放增量脚本按 50 Hz 设计，请使用匹配的控制频率")
    cls = JointExpert if cfg["actual_control"] == "pd_joint_pos" else Expert
    return cls(env, cfg["horizon"])


def panda_table_expert(env, cfg):
    if (env.objective not in ("place", "lift") or cfg["actual_control"] != "pd_ee_delta_pose"
            or env.item.get("shape", "box") != "box" or list(env.item["half_size"]) != [.02]*3):
        raise ValueError("桌面 Panda 专家仅支持末端位姿增量控制下的 4 cm 方块抓放和抬升")
    if cfg["control_hz"] != 50:
        raise ValueError("Panda 桌面增量脚本按 50 Hz 设计，请使用匹配的控制频率")
    return Expert(env, cfg["horizon"])
