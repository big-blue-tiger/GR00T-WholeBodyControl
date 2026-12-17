"""Metric Lab100 layouts shared by simulation, evaluation and Isaac replay.

Only compact layout records enter CPU workers. The geometry below and the
WoodenTable collider in the scene config are calibrated to this exact package.
"""

from functools import cache
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "data/scene/100scene"
PACKAGE = ROOT / "1203_Lab100.usdz"
LOADER = ROOT / "load_scene.py"
BOX_FILE = Path(__file__).resolve().parents[2] / "config/grail/lab_target_boxes.json"
PACKAGE_SHA256 = "ddf57d5b5944bfed6ed51796fe3a099b8b8cb81de33d4dd8779eed3c3cf77da1"
# Anchor, its local Z, local green dot offset (front, lateral, up) in metres.
TARGETS = {
    "RedBin_01": ("OpeningCenter", 0.6546412789477628, (0., 0., .20)),
    "GreyContainer_01": ("OpeningCenter", 0.22157089441308894, (.14, 0., .11)),
    "FoldingTable_01": ("PlacementSurface", 0.727356794208468, (.14, 0., .16)),
}


def _layout(path):
    raw = path.read_bytes()
    doc = json.loads(raw)
    task = doc["task"]
    key = task["target_object_id"]
    target = task["target"]
    if (doc["schema"] != "lab1203.layout.v1" or doc["usdz"] != PACKAGE.name
            or doc["sha256"] != PACKAGE_SHA256 or path.name != f"scene_{doc['scene']:03d}.json"
            or target.split("/")[-1] != key or target in doc["deactivated"]):
        raise ValueError(f"Invalid Lab100 layout: {path}")
    pose = doc["poses"][target]
    anchor, height, offset = TARGETS[key]
    center = np.asarray(pose["xyz_m"]) + [0, 0, height]
    yaw = np.deg2rad(pose["yaw_deg"])
    release = center + [np.cos(yaw) * offset[0], np.sin(yaw) * offset[0], offset[2]]
    region = doc["regions_xy_m"]
    return dict(
        scene_id=doc["scene"], file=path.name, sha256=hashlib.sha256(raw).hexdigest(),
        package_sha256=PACKAGE_SHA256, target_id=key, anchor=f"{target}/Anchors/{anchor}",
        target_position=pose["xyz_m"], target_yaw_deg=pose["yaw_deg"],
        center=center.tolist(), offset=list(offset), release=release.tolist(),
        pickup=region["clear_pickup_xyxy"], aisle=region["clear_aisle_xyxy"],
        robot_radius=doc["checks"]["robot_radius_m"],
    )


@cache
def catalog():
    layouts = [_layout(p) for p in sorted(ROOT.glob("scene_[0-9][0-9][0-9].json"))]
    if not layouts:
        raise FileNotFoundError(f"No Lab100 layouts in {ROOT}")
    return {row["scene_id"]: row for row in layouts}


def check_layout(layout):
    if not layout or catalog().get(layout["scene_id"]) != layout:
        raise ValueError(f"Missing or changed Lab100 episode layout: {layout}")
    return layout


@cache
def _package_hash(mtime_ns, size):
    with PACKAGE.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scene_digest():
    """Freeze the ordered sampling pool, calibration, loader and visual package."""
    stat = PACKAGE.stat()
    if _package_hash(stat.st_mtime_ns, stat.st_size) != PACKAGE_SHA256:
        raise ValueError(f"Lab100 calibration does not match {PACKAGE}")
    digest = hashlib.sha256(LOADER.read_bytes())
    digest.update(BOX_FILE.read_bytes())
    digest.update(b"table-facing-turn-v2")
    digest.update(json.dumps(catalog(), sort_keys=True).encode())
    return digest.hexdigest()


def placement_geometry(cfg, mesh_vertices):
    """Project the complete mesh once per object, including asymmetric handles."""
    from scipy.spatial.transform import Rotation
    from .observations import rotation

    axes = rotation(cfg["table"]["quaternion_wxyz"])
    # Preserve yaw relative to the table (the original table yaw was pi).
    yaw_delta = np.arctan2(axes[1, 0], axes[0, 0]) + np.pi
    obj = Rotation.from_quat(cfg["object"]["quaternion_wxyz"], scalar_first=True)
    quat = (Rotation.from_euler("z", yaw_delta) * obj).as_quat(scalar_first=True)
    vertices = np.asarray(mesh_vertices) @ rotation(quat).T
    local = vertices @ axes
    return dict(quaternion=quat.tolist(), table_min=local.min(axis=0).tolist(),
                table_max=local.max(axis=0).tolist(), xy_min=vertices[:, :2].min(axis=0).tolist(),
                xy_max=vertices[:, :2].max(axis=0).tolist())


def sample_placement(table, geometry, rng, arc):
    """Sample on the tilted top. Table-local -Y points into the aisle."""
    from .observations import rotation

    layouts = catalog()
    layout = layouts[rng.choice(tuple(layouts))]
    radius = arc["radius"]
    angles = np.deg2rad(arc["angle_range_deg"])
    center = np.asarray(table["position"])
    axes = rotation(table["quaternion_wxyz"])
    along, inward, up = axes.T
    half = np.asarray(table["size"]) / 2
    surface = center + half[2] * up
    outward = -inward[:2].copy()
    outward /= np.linalg.norm(outward)
    left = np.array([outward[1], -outward[0]])
    lo, hi = geometry["table_min"], geometry["table_max"]
    pickup = np.asarray(layout["pickup"]).reshape(2, 2)
    lower = pickup[0] - geometry["xy_min"]
    upper = pickup[1] - geometry["xy_max"]
    aisle = np.asarray(layout["aisle"]).reshape(2, 2)
    bottom = -lo[2]
    margin = layout["robot_radius"]
    for _ in range(128):
        gap = rng.uniform(.03, .08)
        depth = -half[1] + gap - lo[1]
        origin = surface + depth * inward + bottom * up
        # Intersect the usable edge length with the blue rectangle, allowing
        # for the tiny yaw of the scanned table and the entire mesh footprint.
        bounds = (np.stack((lower, upper)) - origin[:2]) / along[:2]
        start = max(-half[0] - lo[0], bounds.min(axis=0).max())
        end = min(half[0] - hi[0], bounds.max(axis=0).min())
        if start >= end or depth + hi[1] > half[1] or np.any(lower > upper):
            continue
        rest = origin + rng.uniform(start, end) * along
        # Rejection within this position's feasible arc avoids biasing the
        # pickup distribution towards the middle of the table.
        for _ in range(128):
            angle = rng.uniform(*angles)
            robot = rest[:2] + radius * (np.cos(angle) * outward + np.sin(angle) * left)
            if np.all(robot >= aisle[0] + margin) and np.all(robot <= aisle[1] - margin):
                top = rest[2] - bottom / up[2]
                return layout, rest, robot, top, float(np.rad2deg(angle)), gap
    raise ValueError(f"No safe table and robot placement in {layout['file']}")
