"""Resume a failed release from a stable, post-turn walking boundary."""

import json
from functools import lru_cache

import mujoco
import numpy as np

from .offline_data import SUCCESS_DISTANCE_M
from .offline_sim import COMMAND_NAMES, HANDOFF_STEPS, OfflineEnvironment, recorded_plan
from .plan import PLAN_FPS
from .task import CONTACT_STABLE_STEPS

FINGERS = [
    i for i, name in enumerate(COMMAND_NAMES)
    if name.startswith(("right_hand_middle", "right_hand_index"))
]


@lru_cache(maxsize=1)
def _scene_model(scene_path, model_path):
    return json.loads(scene_path.read_text()), mujoco.MjModel.from_binary_path(str(model_path))


def _hold_end(score, fingers):
    """Last held state boundary, or None for a slip or an ambiguous ending.

    Command i produces state i+1 and score i. A confirmed drop follows
    CONTACT_STABLE_STEPS consecutive states with no hand contact.
    """
    dropped = np.flatnonzero(score["dropped"])
    if not dropped.size:
        if score["carrying"][-1] and fingers[-HANDOFF_STEPS:].min() >= 0.65:
            return len(fingers)
        return None

    end = int(dropped[0]) + 1 - CONTACT_STABLE_STEPS
    if end < HANDOFF_STEPS or not score["carrying"][end - 1]:
        return None
    # Opening must already have started on the command that broke contact.
    before = fingers[end - HANDOFF_STEPS:end]
    opening = fingers[end:end + HANDOFF_STEPS]
    if (before.mean() >= 0.90 and opening[0] < 0.95 and opening.min() < 0.65
            and score["target_distance_m"][end - 1] >= SUCCESS_DISTANCE_M):
        return end
    return None


def _walking_step(qpos, plan, playback, end, fps, seed, stable):
    # Leave a full handoff window on either side within the walking phase.
    turn_end = playback + int(np.ceil(plan.turn_end_frame * fps / PLAN_FPS))
    walk_end = playback + int(np.ceil(plan.walk_end_frame * fps / PLAN_FPS))
    start = max(playback + 4 * fps, turn_end + HANDOFF_STEPS)
    stop = min(walk_end, end) - HANDOFF_STEPS
    if stop < start:
        return None

    steps = np.arange(start, stop + 1)
    previous = steps - HANDOFF_STEPS
    distance = np.linalg.norm(qpos[:, :2] - plan.base_goal_xy, axis=1)
    w, x, y, z = qpos[:, 3:7].T
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    forward = distance[previous] - distance[steps] >= 0.035
    straight = np.abs(yaw[steps] - yaw[previous]) < 0.10
    eligible = steps[forward & straight & stable[steps]]
    if not eligible.size:
        return None
    # A slow physical turn can outlast the planned turn. In that case
    # wait for forward walking instead of handing off mid-turn.
    window = eligible[eligible <= playback + 5 * fps]
    if not window.size:
        return int(eligible[0])
    # The same source episode must produce the same decision on --resume.
    return int(np.random.default_rng(seed).choice(window))


def select_takeover(path, metadata, trace, score, *, release_mode=None):
    times = trace["sim_time"]
    if not np.array_equal(score["time_s"], times[1:]):
        raise ValueError("rule observations do not match the trace timestamps")
    if metadata["command_joint_names"] != COMMAND_NAMES:
        raise ValueError("unsupported command joint order")
    playback_s = metadata["task_events"].get("playback")
    if metadata["label"] != "failure" or playback_s is None:
        return None

    fps = metadata["fps"]
    playback = round(playback_s * fps)
    fingers = trace["command_q"][:, FINGERS]
    if params := metadata["reset"].get("randomization"):
        # Align the opening test with the targets that produced each contact.
        indices = np.maximum(0, np.arange(len(fingers)) - params["hand_delay"])
        fingers = fingers[indices] + np.asarray(params["hand_zero"])[np.asarray(FINGERS) - 29]
    fingers = fingers.mean(axis=1)
    end = _hold_end(score, fingers)
    if end is None or not 0 < playback < end or not score["carrying"][playback - 1]:
        return None

    scene_path = (path.parent / metadata["scene"]).resolve()
    scene, model = _scene_model(scene_path, (path.parent / metadata["model"]).resolve())
    env = OfflineEnvironment(model, scene, None, 0, path.parent.parent, len(times) - 1, scene_path.parent)
    plan = recorded_plan(env, metadata, trace)
    qpos = trace["qpos"]
    obj = qpos[:, env.object_position_columns]
    if np.linalg.norm(obj[end, :2] - obj[0, :2]) <= 0.55:
        return None
    # A stationary failed pickup is not a missed release. For a timeout
    # require that the robot actually reached the destination area.
    if end == len(fingers) and np.linalg.norm(qpos[end, :2] - plan.base_goal_xy) > 0.55:
        return None
    # Align score i with state i+1. Ignore momentary contact chatter for
    # drop detection, but require sustained contact and lift at handoff.
    lifted = obj[1:, 2] >= metadata["reset"]["object_rest"][2] + 0.02
    held = score["carrying"] & lifted & ~score["release_requested"]
    stable = np.zeros(len(times), dtype=bool)
    stable[CONTACT_STABLE_STEPS:] = np.lib.stride_tricks.sliding_window_view(
        held, CONTACT_STABLE_STEPS
    ).all(axis=1)
    step = _walking_step(qpos, plan, playback, end, fps, metadata["seed"], stable)
    if step is None:
        return None

    # resume_carry keeps the original CarryTask clock and sparse command plan.
    return dict(
        reason="rule", rule="failed_release", task_state="resume_carry",
        step=step, time_s=float(times[step]),
        release_by_distance=release_mode != "inherit" or metadata.get("release_by_distance", False),
    )
