"""Select where GRAIL takes over a failed GR00T rollout.

Restart pickup before the grasp or just after a failed grasp. Resume the
existing carry if the hand opened during transport or held on until timeout.
"""

import json
from functools import lru_cache

import mujoco
import numpy as np

from .offline_sim import BOUNDARY_KEYS, COMMAND_NAMES, HANDOFF_STEPS, OfflineEnvironment, load_boundary
from .task import CONTACT_STABLE_STEPS

LIFT_M = 0.02
BELOW_TABLE_M = 0.17
REACH_M = 0.25
PICKUP_AREA_M = 0.55
FINGERS = [
    i for i, name in enumerate(COMMAND_NAMES)
    if name.startswith(("right_hand_middle", "right_hand_index"))
]


@lru_cache(maxsize=1)
def _scene_model(scene_path, model_path):
    return json.loads(scene_path.read_text()), mujoco.MjModel.from_binary_path(str(model_path))


def _stable_runs(mask):
    """Return consecutive true spans as [start, stop), excluding short spans."""
    padded = np.r_[False, mask, False]
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(start, stop) for start, stop in edges.reshape(-1, 2) if stop - start >= CONTACT_STABLE_STEPS]


def _finger_contacts(env, trace, sample_mask):
    keys = ("mujoco_state",) if "mujoco_state" in trace else (*BOUNDARY_KEYS, "sim_time")
    states = {key: trace[key] for key in keys}
    contact = np.zeros(len(sample_mask), dtype=bool)
    for step in np.flatnonzero(sample_mask):
        load_boundary(env, states, step)
        fingers, _ = env.observations.contact_forces(env.data)
        contact[step] = np.linalg.norm(fingers, axis=1).sum() >= 0.1
    return contact


def _after_missed_grasp(closed_runs, contact, hand_distance):
    for start, stop in closed_runs:
        search_start = max(1, start - HANDOFF_STEPS)
        distance = hand_distance[search_start:stop]
        if distance.min() > REACH_M:
            continue

        touched = np.flatnonzero(contact[search_start:stop])
        if touched.size:
            first = max(start, search_start + touched[0] + 1)
            contact_lost = np.flatnonzero(~contact[first:stop])
            if contact_lost.size:
                return first + contact_lost[0]
            continue

        # With no contact, use the frame after closest approach, during closure.
        closest = search_start + np.argmin(distance)
        step = max(start, closest + 1)
        if step < stop:
            return step
    return None


def _moving(qpos):
    w, x, y, z = qpos[:, 3:7].T
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    previous = np.maximum(0, np.arange(len(qpos)) - HANDOFF_STEPS)
    travel = np.linalg.norm(qpos[:, :2] - qpos[previous, :2], axis=1)
    return (travel >= 0.035) | (np.abs(yaw - yaw[previous]) >= 0.10)


def _carry_end_rule(carry_stop, finger_command, object_xyz):
    if carry_stop == len(finger_command):
        return "hold_timeout"

    # At the first frame without a hold, check for an opening away from pickup.
    before = finger_command[max(0, carry_stop - HANDOFF_STEPS):carry_stop]
    after = finger_command[carry_stop:carry_stop + HANDOFF_STEPS]
    left_pickup = np.linalg.norm(object_xyz[carry_stop, :2] - object_xyz[0, :2]) > PICKUP_AREA_M
    if left_pickup and before.mean() >= 0.90 and after[0] < 0.95 and after.min() < 0.65:
        return "opened_during_carry"
    return None


def select_takeover(path, metadata, trace, score, *, release_mode=None):
    """Return a physical state boundary and the task state to use there."""
    times = trace["sim_time"]
    if not np.array_equal(score["time_s"], times[1:]):
        raise ValueError("rule observations do not match the trace timestamps")
    if metadata["command_joint_names"] != COMMAND_NAMES:
        raise ValueError("unsupported command joint order")
    scene_path = (path.parent / metadata["scene"]).resolve()
    scene, model = _scene_model(scene_path, (path.parent / metadata["model"]).resolve())
    env = OfflineEnvironment(model, scene, None, 0, path.parent.parent, len(times) - 1, scene_path.parent)

    qpos = trace["qpos"]
    object_xyz = qpos[:, env.object_position_columns]
    lift = object_xyz[:, 2] - metadata["reset"]["object_rest"][2]

    # Boundary i follows command and score sample i - 1. Pad for the reset state.
    finger_command = trace["command_q"][:, FINGERS].mean(axis=1)
    finger_command = np.r_[finger_command[0], finger_command]
    carrying = np.r_[False, score["carrying"]]
    hand_distance = np.r_[np.inf, score["hand_distance_m"]]
    near_object = hand_distance <= REACH_M

    lifted_runs = _stable_runs(carrying & (lift >= LIFT_M))
    below_table = np.flatnonzero(lift < -BELOW_TABLE_M)
    fell_before_lift = below_table.size > 0 and (not lifted_runs or below_table[0] < lifted_runs[0][0])

    def decision(step, rule, task_state, **evidence):
        if step is None or not 0 < step < len(times) - 1:
            return None
        source_mode = metadata.get("release_by_distance", False)
        by_distance = source_mode if release_mode == "inherit" else (
            release_mode == "distance" or task_state == "resume_carry" or source_mode
        )
        return dict(
            reason="rule", rule=rule, task_state=task_state, step=int(step),
            time_s=float(times[step]), release_by_distance=by_distance, **evidence,
        )

    # 1. Opened during carry or held until timeout. Resume active transport.
    if lifted_runs and not fell_before_lift:
        _, carry_stop = _stable_runs(carrying)[-1]
        rule = _carry_end_rule(carry_stop, finger_command, object_xyz)
        if rule is not None:
            playback = metadata["task_events"].get("playback", np.inf)
            usable = carrying & ~np.r_[False, score["dropped"]] & (times >= playback)
            if release_mode == "inherit":
                usable &= ~np.r_[False, score["release_requested"]]
            usable[carry_stop:] = False
            usable[-1] = False
            carry_runs = _stable_runs(usable)
            if not carry_runs:
                return None

            start, stop = carry_runs[-1]
            moving_steps = np.flatnonzero(_moving(qpos)[start:stop]) + start
            has_motion = bool(moving_steps.size)
            if not has_motion and rule != "hold_timeout":
                return None
            step = moving_steps[len(moving_steps) // 2] if has_motion else (start + stop) // 2
            return decision(step, rule, "resume_carry", moving=has_motion)

    # 2. Knocked off the table or slipped after lifting. Rewind before the grasp.
    if lifted_runs or fell_before_lift:
        end = below_table[0] if fell_before_lift else lifted_runs[0][0]
        closing = np.flatnonzero(near_object[:end] & (finger_command[:end] >= 0.15))
        first_closing = closing[0] if closing.size else end
        before_closing = near_object & (np.arange(len(times)) < first_closing)
        contacts = np.flatnonzero(_finger_contacts(env, trace, before_closing))
        anchor = contacts[0] if contacts.size else (closing[0] if closing.size else None)
        if anchor is None or anchor <= 1:
            return None
        rule = "knocked_off_table" if fell_before_lift else "lost_grasp"
        return decision(max(1, anchor - HANDOFF_STEPS), rule, "restart_pickup")

    # 3. No sustained lift. Retry from a closed-hand frame after the miss.
    finger_position = qpos[:, env.qadr[FINGERS]].mean(axis=1)
    closed = (finger_command >= 0.65) & (finger_position >= 0.50)
    closed_runs = _stable_runs(closed)
    if not closed_runs:
        return None
    lost_carry = np.flatnonzero(carrying[:-1] & ~carrying[1:]) + 1
    if lost_carry.size and closed[lost_carry[0]]:
        step = lost_carry[0]
    else:
        contact = _finger_contacts(env, trace, near_object)
        step = _after_missed_grasp(closed_runs, contact, hand_distance)
    return decision(step, "missed_grasp", "restart_pickup")
