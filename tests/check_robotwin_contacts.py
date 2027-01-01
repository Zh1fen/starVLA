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
    _fix_mesh_inertia,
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


def mesh(scene, root, name, idx, xyz, tilt=None):
    asset = root / "assets" / "objects" / name
    scale = json.loads((asset / f"model_data{idx}.json").read_text())["scale"]
    builder = scene.create_actor_builder()
    builder.add_multiple_convex_collisions_from_file(str(asset / "collision" / f"base{idx}.glb"), scale=scale)
    r = UPRIGHT if tilt is None else Rotation.from_rotvec(tilt) * UPRIGHT
    builder.initial_pose = sapien.Pose(xyz, np.roll(r.as_quat(), 1))
    actor = builder.build(name=name)
    return actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)


def check_inertia(root):
    for name, idx, mass in [
        ("020_hammer", 0, 0.001), ("071_can", 3, 0.01), ("074_displaystand", 3, 0.01),
        ("048_stapler", 2, 0.01), ("050_bell", 0, 0.01), ("099_fan", 4, 0.01),
        ("100_seal", 3, 0.05), ("105_sauce-can", 0, 0.01), ("039_mug", 0, 0.01),
        ("050_bell", 1, 0.05),
    ]:
        scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
        body = mesh(scene, root, name, idx, [0, 0, 0.15])
        default_mass, original = body.mass, body.inertia.copy()
        assert not _fix_mesh_inertia(body)
        body.mass = mass
        before = body.cmass_local_pose.to_transformation_matrix()
        assert _fix_mesh_inertia(body), name
        np.testing.assert_allclose(body.inertia, original * (mass / default_mass), rtol=2e-4)
        np.testing.assert_allclose(body.cmass_local_pose.to_transformation_matrix(), before, atol=1e-6)
        assert np.isclose(body.mass, mass) and not _fix_mesh_inertia(body)
    print("PASS mesh inertia, mass, center of mass and idempotence")


def check_pad():
    for task, key, half in [("move_stapler_pad", "pad_pose", 0.0005), ("place_fan", "target_pose", 0.001)]:
        for profile in ("official", "stable", "stable_v2"):
            env = SimpleNamespace()

            def load_actors():
                builder = env.scene.create_actor_builder()
                builder.add_box_collision(half_size=[0.05, 0.03, half])
                builder.initial_pose = sapien.Pose([0.1, 0, 0.741])
                actor = builder.build(name="box")
                env.pad = SimpleNamespace(actor=actor, get_pose=actor.get_pose)
                setattr(env, key, [0.1, 0, 0.741, 1, 0, 0, 0])

            env.load_actors = load_actors
            configure_physics(env, task, profile)
            for bias in (-0.0248, 0.0, -0.007):
                env.table_z_bias = bias
                env.scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
                env.load_actors()
                expected = 0.741 + (bias if profile == "stable_v2" else 0)
                np.testing.assert_allclose(env.pad.get_pose().p, [0.1, 0, expected], atol=1e-6)
                np.testing.assert_allclose(getattr(env, key), [0.1, 0, expected, 1, 0, 0, 0], atol=1e-6)
    print("PASS pad and target heights across scene resets")



def load(scene, root, task, seed):
    rng = np.random.default_rng(seed)

    def spawn(name, idx, xyz, tilt=None, mass=0.01):
        mesh(scene, root, name, idx, xyz, tilt).mass = mass

    if task in ("place_can_basket", "place_object_basket"):
        angle = rng.uniform(-0.26, 0.26)
        x = rng.uniform(-0.032, 0.032)
        z = rng.uniform(0.09, 0.19) + 0.11
        spawn("110_basket", seed % 2, [0, 0, 0.001], mass=0.5)
        if task == "place_can_basket":
            spawn("071_can", [0, 1, 2, 3, 5, 6][seed % 6], [x, 0, z], [0, angle, 0])
        else:
            spawn("057_toycar", seed % 6, [x, 0, z], [0, angle, 0])
    elif task == "place_bread_basket":
        spawn("076_breadbasket", seed % 5, [0, 0, 0.002])
        spawn("075_bread", [1, 3, 5, 0, 6][seed % 5], [0, 0, 0.079])
        spawn("075_bread", [0, 1, 3, 5, 6][seed % 5], [*rng.uniform(-0.03, 0.03, 2), 0.177], rng.uniform(-0.25, 0.25, 3))
    else:
        three = task == "stack_bowls_three"
        spawn("002_bowl", 3, [0, 0, 0.001])
        if three:
            spawn("002_bowl", 3, [0.006, 0, 0.062], rng.uniform(-0.03, 0.03, 3))
        spawn("002_bowl", 3, [*rng.uniform(-0.036, 0.036, 2), 0.144 if three else 0.11], rng.uniform(-0.4, 0.4, 3))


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
        assert (body.max_depenetration_velocity == MAX_DEPENETRATION_M_S) == (profile != "official")
    if profile == "stable_v2" and seed == CASES[task][0]:
        assert any(info["inertia_corrections"].values()), task
    peak = 0.0
    for _ in range(260 if task in ("place_can_basket", "place_object_basket") else 91):
        scene.step()
        speeds = np.array([np.linalg.norm(c.linear_velocity) for c in bodies])
        assert np.isfinite(speeds).all(), (task, seed, profile)
        peak = max(peak, float(speeds.max()))
        # Stop before a fall off the table can be mistaken for a contact spike.
        if peak > 7 or min(c.entity_pose.p[2] for c in bodies) < -0.05:
            break
    return peak


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("ROBOTWIN_PATH", ".")))
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    assert configure_physics(SimpleNamespace(), "click_bell", "stable")["effective"] == "official"
    check_inertia(args.root)
    check_pad()
    failed = []
    for task, (quick, count) in CASES.items():
        for profile in ("official", "stable", "stable_v2"):
            seeds = range(count) if args.sweep else [quick]
            peaks = [drop(args.root, task, seed, profile) for seed in seeds]
            # h <= 0.30 m. A free fall to z = -0.05 m reaches only 2.62 m/s.
            spikes = [seed for seed, v in zip(seeds, peaks) if v > 3]
            print(task, profile, f"peak={max(peaks):.3f} m/s", f"spikes={len(spikes)}/{len(peaks)}", spikes, flush=True)
            if profile != "official" and spikes:
                failed.append((task, spikes))
    if failed:
        raise RuntimeError(f"Unstable contacts: {failed}")


if __name__ == "__main__":
    main()
