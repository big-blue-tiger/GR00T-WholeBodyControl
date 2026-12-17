"""Named tasks and episode prompts shared by live and offline GRAIL."""

import re


DEFAULT_TASK_NAME = "lab_carry"
DEFAULT_TASK_TEMPLATE = "Pick up the {object} from the table{turn} and release it above the {target}."
OFFLINE_TASKS = dict.fromkeys((DEFAULT_TASK_NAME, "throw_trash_into_bin"), DEFAULT_TASK_TEMPLATE)
TARGET_NAMES = {
    "RedBin_01": "red bin",
    "GreyContainer_01": "gray container on the chair",
    "FoldingTable_01": "folding table",
}


def turn_phrase(angle):
    import math

    if not angle:
        return ""
    side = "left" if angle > 0 else "right"
    degrees = round(abs(math.degrees(angle)), 9)
    if degrees < 30:
        return f"turn slightly to the {side}"
    if degrees < 90:
        return f"turn to the {side}"
    if degrees < 140:
        return f"make a sharp {side} turn"
    if degrees < 160:
        return f"turn sharply back to the {side}"
    if degrees < 175:
        return f"make a near U-turn to the {side}"
    return f"turn completely around to the {side}"


def describe_task(template, object_key, turn_command, target_id):
    asset_name = re.fullmatch(r".+?__(.+)_\d+__\d+", object_key)
    object_name = (asset_name.group(1) if asset_name else object_key).replace("_", " ")
    turn = f", {turn_phrase(turn_command)}," if turn_command else ""
    return template.replace("{object}", object_name).replace("{turn}", turn).replace("{target}", TARGET_NAMES[target_id])
