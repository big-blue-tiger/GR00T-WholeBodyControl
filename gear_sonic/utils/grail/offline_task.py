"""Named tasks and episode prompts shared by live and offline GRAIL."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class OfflineTask:
    prompt: str
    release_position_scene: tuple[float, float, float]


DEFAULT_TASK_NAME = "throw_trash_into_bin"
OFFLINE_TASKS = {
    DEFAULT_TASK_NAME: OfflineTask(
        prompt="Pick up the {object} from the table{turn} and release it above the red bin.",
        # Metres in the scanned scene frame, 0.35 m above the bin opening.
        release_position_scene=(-3.568, -3.073, 0.85),
    ),
}
DEFAULT_TASK_TEMPLATE = OFFLINE_TASKS[DEFAULT_TASK_NAME].prompt


def release_position_world(config, position_scene):
    import numpy as np

    from .observations import rotation

    position = np.asarray(position_scene, dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("A release target requires three finite metre values")
    background = config.get("isaac_scene", {})
    if "quaternion_wxyz" not in background or "translation" not in background:
        raise ValueError("A release target in scene coordinates requires an isaac_scene transform")
    return (rotation(background["quaternion_wxyz"]) @ position + background["translation"]).tolist()


def describe_task(template, object_key, turn_command):
    asset_name = re.fullmatch(r".+?__(.+)_\d+__\d+", object_key)
    object_name = (asset_name.group(1) if asset_name else object_key).replace("_", " ")
    if turn_command > 0:
        turn = ", turn around to the left,"
    elif turn_command < 0:
        turn = ", turn around to the right,"
    else:
        turn = ""
    return template.replace("{object}", object_name).replace("{turn}", turn)
