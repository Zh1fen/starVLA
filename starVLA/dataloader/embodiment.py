"""读取机器人描述，确保模型和数据加载器使用同一套相机、关节与统计量。"""

import json
from pathlib import Path


def robotwin_embodiment(stats):
    """将官方 ALOHA 的左右臂和夹爪统计量重排成数据集的 14 维顺序。"""
    template = (
        Path(__file__).resolve().parents[2] / "examples/simBenchmarks/Robotwin/train_files/lingbot_v2/robotwin.json"
    )
    spec = json.loads(template.read_text())
    statistics = {}
    for tag, source in (("state", "observation.state"), ("action", "action")):
        arm = stats[source + ".arm.position"]
        grip = stats[source + ".effector.position"]
        statistics[tag] = {}
        for key in ("q01", "q99", "mean", "std"):
            if key in ("mean", "std") and key not in arm:
                continue
            joints, fingers = arm[key], grip[key]
            if len(joints) != 12 or len(fingers) != 2:
                raise ValueError(f"Invalid RoboTwin {source} {key} statistics")
            statistics[tag][key] = joints[:6] + fingers[:1] + joints[6:] + fingers[1:]
    # 保留权重随附的原始精度，模板只提供相机顺序和槽位。
    spec["statistics"] = statistics
    return spec


def load_embodiment(assets, explicit=None):
    """训练配置优先，其次使用转换产物内的描述，最后兼容早期 50K 产物。"""
    if explicit:
        return json.loads(Path(explicit).read_text())
    assets = Path(assets)
    bundled = assets / "embodiment.json"
    if bundled.is_file():
        return json.loads(bundled.read_text())
    legacy = assets / "norm_stats.json"
    if legacy.is_file():
        return robotwin_embodiment(json.loads(legacy.read_text()))
    raise ValueError("Select framework.embodiment for the task-independent base checkpoint")
