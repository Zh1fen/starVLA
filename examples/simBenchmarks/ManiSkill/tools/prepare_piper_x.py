"""将官方 PiPER X + AGX Gripper 的固定版本展开为 SAPIEN URDF，无需 ROS。"""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

REVISION = "680fa925cd00db7e2628563d2edc5540963045de"
OUTPUT = Path("playground/Datasets/piper_x") / REVISION[:8]


def convert(source, dest):
    root = ET.parse(source/"piper_x/urdf/piper_x_description.urdf").getroot()
    gripper = ET.parse(source/"piper_x/urdf/piper_x_with_gripper_description.xacro").getroot()
    if root.get("name") != "piper_x":
        raise ValueError("需要官方 PiPER X 模型")
    # BaseAgent 固定基座。去掉 ROS world 和用于发布开口宽度的无质量虚拟连杆。
    for node in list(root):
        if node.get("name") in ("world", "world_to_base_link"):
            root.remove(node)
    for node in gripper:
        if node.tag in ("joint", "link") and node.get("name") not in ("gripper", "gripper_link"):
            root.append(node)
    for j in root.findall("joint"):
        mimic = j.find("mimic")
        if mimic is not None:
            # 两指直接使用原始滑轨和限位。由控制器给出 q2 = -q1。
            j.remove(mimic)
    ET.SubElement(root, "link", name="tcp")
    joint = ET.SubElement(root, "joint", name="tool_center", type="fixed")
    ET.SubElement(joint, "parent", link="gripper_base")
    ET.SubElement(joint, "child", link="tcp")
    ET.SubElement(joint, "origin", xyz="0 0 0.13", rpy="0 0 0")
    for mesh in root.iter("mesh"):
        rel = Path(mesh.get("filename").split("/agx_arm_urdf/")[-1])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(rel)
        (dest/rel).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source/rel, dest/rel)
        mesh.set("filename", rel.as_posix())
    shutil.copyfile(source/"LICENSE", dest/"LICENSE")
    ET.indent(root)
    ET.ElementTree(root).write(dest/"piper_x.urdf", encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="agilexrobotics/agx_arm_urdf 检出目录")
    source = parser.parse_args().source
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"请检出 {REVISION}")
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        dest = Path(tmp)/"asset"
        dest.mkdir()
        convert(source, dest)
        dest.rename(OUTPUT)
    print(OUTPUT/"piper_x.urdf")
