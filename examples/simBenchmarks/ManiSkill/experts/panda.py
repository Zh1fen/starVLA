"""Panda 抓放和推块示范，支持笛卡尔增量和关节规划。"""
import numpy as np

from starVLA.simulation.maniskill import PICK, register_policy, register_solver

from .skills import PickProfile, box_contact, cartesian_deltas, pick_path, push_targets, retry_pick, stage_done

PANDA = PickProfile(.14, .020, .16, .044, .15, (35, 36, 24, 38, 48, 34, 22, 32))
FEEDBACK = PickProfile(.105, .020, .139, .043, .155, (35, 36, 24, 38, 48, 34, 22, 32))


def waypoints(cube, goal):
    """保留旧版关节规划和插件使用的四元组接口。"""
    return [(s.position, s.position[2], s.grip, s.steps) for s in pick_path(cube, goal, PANDA)]


class Expert:
    """按物体初始位置生成笛卡尔轨迹，每次返回一段增量动作。"""
    def __init__(self, env, horizon, half_height=.020):
        path = pick_path(env.cube.pose.sp.p, env.goal_site.pose.sp.p, PANDA,
                         objective=getattr(env, "objective", "place"), half_height=half_height)
        self._targets = np.repeat([s.target() for s in path], [s.steps for s in path], axis=0)
        self.horizon = horizon

    def __call__(self, obs):
        steps = obs["step"] + np.arange(self.horizon)
        plan = self._targets[np.minimum(steps, len(self._targets)-1)]
        return cartesian_deltas(obs["state"][-7:-4], plan, gain=.9, limit=.055)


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

    phases = pick_path(cube, goal, FEEDBACK)
    row = dict(seed=seed, xy=cube[:2].tolist(), speed=speed, offset=offset.tolist(), ends={}, retries=0)
    steps = 0

    def grasped():
        return bool(robot.agent.is_grasping(robot.cube).item())

    while phases:
        stage = phases.pop(0)
        name, target = stage.name, stage.position
        for t in range(80):
            x = ms.state(robot)
            delta = target - x[9:12]
            if stage_done(name, t, delta, x[7:9].mean(), grasped):
                row["ends"][name] = steps
                break
            if not row["retries"] and ((name == "close" and t >= 20) or (name == "lower" and t >= 36)):
                # 卡在桌面、碰到物体边缘或夹空。已有抓取接触时禁止松爪重抓。
                if not grasped():
                    row["retries"] += 1
                    row["recovery"] = dict(stage=name, step=steps, tcp=x[9:12].tolist(),
                                           target=target.tolist(), cube=robot.cube.pose.sp.p.tolist())
                    phases = retry_pick(x[9:12], robot.cube.pose.sp.p, goal, FEEDBACK)
                    break
            if name == "approach" and t < 6 and not row["retries"]:
                delta[:2] += offset
            env.step(command(delta, stage.grip))
            steps += 1
            if steps > 274:
                return dict(row, ok=False, stuck=name, steps=steps)
        else:
            return dict(row, ok=False, stuck=name, steps=steps)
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
    """Panda 推块。原生 PushCube 和自定义桌面共用接近、下压、推进动作。"""

    def __init__(self, env, cfg):
        native = cfg["env_id"] == "PushCube-v1" and cfg["robot_type"] == "panda"
        table = (cfg["env_id"] == "StarVLA-Tabletop-v1" and env.objective == "push"
                 and cfg["robot_type"] in ("panda", "panda_wristcam"))
        if not (native or table) or cfg["actual_control"] != "pd_ee_delta_pose":
            raise ValueError("推块专家需要 Panda、推块任务和 pd_ee_delta_pose")
        if cfg["control_hz"] != 50:
            raise ValueError("Panda 推块增量脚本按 50 Hz 设计，请使用匹配的控制频率")
        self.horizon = cfg["horizon"]
        self.position = (env.obj if native else env.cube).pose.sp.p.copy()
        self.goal = (env.goal_region if native else env.goal_site).pose.sp.p.copy()
        self.half = float(env.cube_half_size) if native else box_contact(env.item)

    def __call__(self, obs):
        steps = np.arange(self.horizon) + obs["step"]
        targets = push_targets(self.position, self.goal, steps, half_width=self.half)
        return cartesian_deltas(obs["state"][-7:-4], targets, gain=1., limit=.052)


@register_policy("pick")
def pick_expert(env, cfg):
    if cfg["env_id"] != PICK or cfg["actual_control"] not in ("pd_joint_pos", "pd_ee_delta_pose"):
        raise ValueError("抓放专家要求 StarVLA 抓放任务及对应的关节或笛卡尔控制")
    if cfg["actual_control"] == "pd_ee_delta_pose" and cfg["control_hz"] != 50:
        raise ValueError("Panda 抓放增量脚本按 50 Hz 设计，请使用匹配的控制频率")
    cls = JointExpert if cfg["actual_control"] == "pd_joint_pos" else Expert
    return cls(env, cfg["horizon"])


def panda_table_expert(env, cfg):
    if env.objective == "push":
        return PushExpert(env, cfg)
    if env.objective not in ("place", "lift") or cfg["actual_control"] != "pd_ee_delta_pose":
        raise ValueError("桌面 Panda 专家需要末端位姿增量控制和已支持的任务")
    if cfg["control_hz"] != 50:
        raise ValueError("Panda 桌面增量脚本按 50 Hz 设计，请使用匹配的控制频率")
    return Expert(env, cfg["horizon"], box_contact(env.item))
