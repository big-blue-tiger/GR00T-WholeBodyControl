"""Measure the distance from the grasping thumb joint to the object body origin."""

from collections import Counter, defaultdict
import csv
import fcntl
from functools import lru_cache
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .offline_data import episodes

JOINT = "right_hand_thumb_0_joint"
OBJECT = "grail_object"


def mean_distance(model, qpos):
    """Average Euclidean distances at recorded state boundaries, in world metres."""
    data = mujoco.MjData(model)
    joint = model.joint(JOINT).id
    obj = model.body(OBJECT).id
    distances = np.empty(len(qpos))
    for i, state in enumerate(qpos):
        data.qpos[:] = state
        mujoco.mj_kinematics(model, data)
        distances[i] = np.linalg.norm(data.xanchor[joint] - data.xpos[obj])
    return float(distances.mean())


def episode_row(path, load_model):
    meta = json.loads(path.read_text())
    events = meta.get("task_events", {})
    row = dict(
        episode_index=meta["episode_index"], object_key=meta["object_key"], label=meta["label"],
        picked_up_s=events.get("picked_up"), drop_requested_s=events.get("drop_requested"),
        frames=0, mean_distance_m=None, status="not_success",
    )
    if row["label"] != "success":
        return row
    for event in ("picked_up", "drop_requested"):
        if events.get(event) is None:
            row["status"] = f"missing_{event}"
            return row

    # Task events are recorded after a physics step, at the matching qpos boundary.
    start = round(row["picked_up_s"] * meta["fps"])
    stop = round(row["drop_requested_s"] * meta["fps"])
    if not 0 <= start < stop <= meta["transitions"]:
        row["status"] = "invalid_interval"
        return row
    model = load_model((path.parent / meta["model"]).resolve())
    with np.load(path.parent / "trace.npz", allow_pickle=False) as archive:
        qpos = archive["qpos"]
    if qpos.shape != (meta["transitions"] + 1, model.nq):
        raise ValueError(f"Recorded states do not match the model or episode duration: {path}")
    distance = mean_distance(model, qpos[start:stop])
    if not math.isfinite(distance):
        raise ValueError(f"Non-finite grasp distance: {path}")
    row.update(frames=stop - start, mean_distance_m=distance, status="measured")
    return row


def summarize(rows, percent):
    distances = sorted(row["mean_distance_m"] for row in rows if row["status"] == "measured")
    closest = distances[:math.ceil(len(distances) * percent / 100)]
    return dict(
        episodes=len(rows), successes=sum(row["label"] == "success" for row in rows),
        measured=len(distances), selected=len(closest),
        threshold_m=closest[-1] if closest else None,
        selected_mean_m=math.fsum(closest) / len(closest) if closest else None,
        excluded=dict(Counter(row["status"] for row in rows if row["status"] != "measured")),
    )


def export_distance_selection(dataset_dir, report):
    """Publish one active percentile, merging partial runs only at the same percentile."""
    directory = Path(dataset_dir) / "distance_selection"
    directory.mkdir(exist_ok=True)
    path = directory / "distance_selection.json"
    selection = {key: report[key] for key in ("joint", "object_body", "interval", "top_percent")}
    # Serialize read-modify-write when multiple collections share a dataset.
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        objects = {}
        if path.exists():
            previous = json.loads(path.read_text())
            if any(previous.get(k) != selection[k] for k in ("joint", "object_body", "interval")):
                raise ValueError(f"Incompatible distance selection: {path}")
            if previous["top_percent"] == selection["top_percent"]:
                objects = previous["by_object"]
        for key, stats in report["by_object"].items():
            objects[key] = {field: stats[field] for field in ("threshold_m", "measured", "selected")}
        selection["by_object"] = objects
        pending = path.with_suffix(".json.tmp")
        pending.write_text(json.dumps(selection, indent=2, allow_nan=False) + "\n")
        pending.replace(path)
    print(f"[Grasp] Exported {len(report['by_object'])} object thresholds to {path}", flush=True)


def write_grasp_stats(root, percent, *, dataset_dir=None):
    root = Path(root)
    paths = episodes(root)
    if not paths:
        raise ValueError(f"No episodes found in {root}")
    if not 0 < percent <= 100:
        raise ValueError("percentage must be in (0, 100]")

    # Collection assigns consecutive episode indices to the same object.
    @lru_cache(maxsize=1)
    def load_model(path):
        return mujoco.MjModel.from_binary_path(str(path))

    rows = [episode_row(path, load_model) for path in paths]
    groups = defaultdict(list)
    for row in rows:
        groups[row["object_key"]].append(row)
    report = dict(
        joint=JOINT, object_body=OBJECT, interval="[picked_up, drop_requested)", top_percent=percent,
        overall=summarize(rows, percent),
        by_object={key: summarize(group, percent) for key, group in groups.items()},
    )
    with (root / "grasp_distances.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "grasp_stats.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if dataset_dir is not None:
        export_distance_selection(dataset_dir, report)
    print(f"[Grasp] closest {percent:g}% in {root}: {json.dumps(report['overall'])}", flush=True)
    return report
