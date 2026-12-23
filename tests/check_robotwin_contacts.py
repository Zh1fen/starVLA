"""用 RoboTwin 真实碰撞网格做 CPU 落体对照，不需要模型、渲染或 GPU。"""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sapien
from scipy.spatial.transform import Rotation

from examples.simBenchmarks.Robotwin.eval_files.lingbot_v2.eval_robotwin import (
    MAX_DEPENETRATION_M_S,
    configure_physics,
)


# task: (quick regression case, number of cases in the sweep)
CASES = {
    "place_can_basket": (0, 60),
    "place_object_basket": (29, 60),
    "stack_bowls_two": (0, 100),
    "stack_bowls_three": (60, 100),
    "place_bread_basket": (25, 100),
}
UPRIGHT = Rotation.from_quat([0.5] * 4)


def load(scene, root, task, seed):
    rng = np.random.default_rng(seed)

    def mesh(name, idx, xyz, tilt=None, mass=0.01):
        asset = root / "assets" / "objects" / name
        scale = json.loads((asset / f"model_data{idx}.json").read_text())["scale"]
        builder = scene.create_actor_builder()
        builder.add_multiple_convex_collisions_from_file(str(asset / "collision" / f"base{idx}.glb"), scale=scale)
        r = UPRIGHT if tilt is None else Rotation.from_rotvec(tilt) * UPRIGHT
        builder.initial_pose = sapien.Pose(xyz, np.roll(r.as_quat(), 1))
        actor = builder.build(name=name)
        actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent).mass = mass

    if task in ("place_can_basket", "place_object_basket"):
        angle = rng.uniform(-0.26, 0.26)
        x = rng.uniform(-0.032, 0.032)
        z = rng.uniform(0.09, 0.19) + 0.11
        mesh("110_basket", seed % 2, [0, 0, 0.001], mass=0.5)
        if task == "place_can_basket":
            mesh("071_can", [0, 1, 2, 3, 5, 6][seed % 6], [x, 0, z], [0, angle, 0])
        else:
            mesh("057_toycar", seed % 6, [x, 0, z], [0, angle, 0])
    elif task == "place_bread_basket":
        mesh("076_breadbasket", seed % 5, [0, 0, 0.002])
        mesh("075_bread", [1, 3, 5, 0, 6][seed % 5], [0, 0, 0.079])
        mesh("075_bread", [0, 1, 3, 5, 6][seed % 5], [*rng.uniform(-0.03, 0.03, 2), 0.177], rng.uniform(-0.25, 0.25, 3))
    else:
        three = task == "stack_bowls_three"
        mesh("002_bowl", 3, [0, 0, 0.001])
        if three:
            mesh("002_bowl", 3, [0.006, 0, 0.062], rng.uniform(-0.03, 0.03, 3))
        mesh("002_bowl", 3, [*rng.uniform(-0.036, 0.036, 2), 0.144 if three else 0.11], rng.uniform(-0.4, 0.4, 3))


def drop(root, task, seed, profile):
    scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
    scene.timestep = 1 / 250
    table = scene.create_actor_builder()
    table.add_box_collision(half_size=[0.6, 0.4, 0.03])
    table.initial_pose = sapien.Pose([0, 0, -0.03])
    table.build_static(name="table")
    env = SimpleNamespace(scene=scene, load_actors=lambda: load(scene, root, task, seed))
    info = configure_physics(env, task, profile)
    env.load_actors()
    bodies = scene.physx_system.rigid_dynamic_components
    assert info["effective"] == profile and len(bodies) >= 2
    for body in bodies:
        assert (body.max_depenetration_velocity == MAX_DEPENETRATION_M_S) == (profile == "stable")
    peak = 0.0
    for _ in range(260 if task in ("place_can_basket", "place_object_basket") else 91):
        scene.step()
        speeds = np.array([np.linalg.norm(c.linear_velocity) for c in bodies])
        assert np.isfinite(speeds).all(), (task, seed, profile)
        peak = max(peak, float(speeds.max()))
        # Stop before a fall off the table can be mistaken for a contact spike.
        if peak > 7 or min(c.pose.p[2] for c in bodies) < -0.05:
            break
    return peak


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("ROBOTWIN_PATH", ".")))
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    assert configure_physics(SimpleNamespace(), "click_bell", "stable")["effective"] == "official"
    failed = []
    for task, (quick, count) in CASES.items():
        for profile in ("official", "stable"):
            seeds = range(count) if args.sweep else [quick]
            peaks = [drop(args.root, task, seed, profile) for seed in seeds]
            # h <= 0.30 m. A free fall to z = -0.05 m reaches only 2.62 m/s.
            spikes = [seed for seed, v in zip(seeds, peaks) if v > 3]
            print(task, profile, f"peak={max(peaks):.3f} m/s", f"spikes={len(spikes)}/{len(peaks)}", spikes, flush=True)
            if profile == "stable" and spikes:
                failed.append((task, spikes))
    if failed:
        raise RuntimeError(f"Unstable contacts: {failed}")


if __name__ == "__main__":
    main()
