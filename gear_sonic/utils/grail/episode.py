"""Shared scene reset for live control and simulation-clock data collection."""

import json
from pathlib import Path
import pickle

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .lab_scene import sample_placement
from .offline_task import turn_phrase
from .plan import PLAN_FPS, carry_from_pose, plan_carry_to_position
from .randomization import apply_physics


def load_initial_pose(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        initial = json.loads(path.read_text())
    else:
        with path.open("rb") as stream:
            initial = pickle.load(stream)
    for name, size in (
        ("dof", 29), ("hand_dof_pos", 14), ("root_rot", 4), ("root_trans_offset", 3)
    ):
        field = np.asarray(initial[name])
        if field.shape != (size,) or not np.isfinite(field).all():
            raise ValueError(f"Invalid initial pose field {name}")
    arc = initial.setdefault("spawn_arc", {"radius": 1.85, "angle_range_deg": [-45, 45]})
    if arc["radius"] != 1.85 or list(arc["angle_range_deg"]) != [-45, 45]:
        raise ValueError("Lab100 requires a 1.85 m spawn arc within +/-45 degrees")
    return initial


def reset_scene(model, data, cfg, manifest, initial, rng, planner, params=None):
    apply_physics(model, data, manifest, params)
    mujoco.mj_resetData(model, data)
    table = cfg["table"]
    table_pos, table_quat = table["position"], table["quaternion_wxyz"]
    geometry = manifest["placement"]
    obj_quat = np.asarray(geometry["quaternion"])
    layout, rest, robot_xy, top, angle, gap = sample_placement(table, geometry, rng, initial["spawn_arc"])
    robot_pos = np.r_[robot_xy, initial["root_trans_offset"][2] + cfg["robot"]["init_z_offset"]]
    direction = rest[:2] - robot_xy
    yaw = np.arctan2(direction[1], direction[0])
    initial_rot = Rotation.from_quat(initial["root_rot"])
    initial_yaw = np.arctan2(initial_rot.as_matrix()[1, 0], initial_rot.as_matrix()[0, 0])
    quat = (Rotation.from_euler("z", yaw - initial_yaw) * initial_rot).as_quat()[[3, 0, 1, 2]]
    data.qpos[:7] = np.r_[robot_pos, quat]
    for field, names in (
        ("dof", cfg["robot"]["initial_body_joint_names"]),
        ("hand_dof_pos", cfg["robot"]["initial_hand_joint_names"]),
    ):
        for name, value in zip(names, initial[field]):
            data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    inward = Rotation.from_quat(table_quat, scalar_first=True).as_matrix()[:2, 1]
    plan = plan_carry_to_position(rest, obj_quat, np.arctan2(inward[1], inward[0]), layout["release"],
                                  rng.uniform(*planner.lift_range), planner)
    address = model.jnt_qposadr[model.joint("grail_object_joint").id]
    data.qpos[address:address + 7] = np.r_[
        rest + [0, 0, cfg["object"]["init_z_offset"]], obj_quat
    ]
    poses = [
        ("grail_" + layout["target_id"], layout["target_position"],
         Rotation.from_euler("z", layout["target_yaw_deg"], degrees=True).as_quat(scalar_first=True)),
        ("grail_table", table_pos, table_quat),
        ("grail_carry", plan.carry_position, plan.carry_quaternion),
        ("grail_release", plan.final_position, plan.final_quaternion),
    ]
    for name, pos, orientation in poses:
        index = model.body_mocapid[model.body(name).id]
        data.mocap_pos[index] = pos
        data.mocap_quat[index] = orientation
    mujoco.mj_forward(model, data)
    details = dict(
        layout=layout, robot_initial=data.qpos[:7].tolist(), spawn_angle_deg=angle,
        edge_gap_m=gap, turn_angle=plan.turn_angle, turn_phrase=turn_phrase(plan.turn_angle),
        table_top=top, object_rest=rest.tolist(),
        object_initial=data.qpos[address:address + 7].tolist(),
        carry=plan.carry_position.tolist(), release=plan.final_position.tolist(),
        base_goal_xy=plan.base_goal_xy.tolist(),
        plan_drop_s=plan.hold_end_frame / 25, collision=manifest["collision_note"],
    )
    if params:
        details["randomization"] = params
    return plan, details


def refine_turn(model, data, pelvis, task, planner, reset):
    """Lock one same-side correction when the stable grasp starts playback."""
    base = data.xpos[pelvis, :2]
    forward = data.xmat[pelvis].reshape(3, 3)[:2, 0]
    plan = carry_from_pose(task.plan.carry_position, task.plan.carry_quaternion, base, forward,
                           reset["layout"]["release"], planner, side=reset["turn_angle"])
    task.plan = plan
    data.mocap_quat[model.body("grail_release").mocapid[0]] = plan.final_quaternion
    return dict(step=task.steps, base_xy=base.tolist(), forward_xy=forward.tolist(),
                turn_angle=plan.turn_angle, base_goal_xy=plan.base_goal_xy.tolist(),
                plan_drop_s=plan.hold_end_frame / PLAN_FPS)
