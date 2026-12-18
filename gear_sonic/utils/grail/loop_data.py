"""Data contracts shared by collection, takeover, export and the closed training loop."""

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .assets import collection_objects
from .offline_data import episodes, load_episode, recovery_step
from .randomization import sample
from .render_pipeline import atomic_json
from .rollout_manifest import check_case, read_json


def thresholds(table, objects, percent):
    from .grasp_distance import JOINT, OBJECT

    if (table["joint"], table["object_body"], table["interval"], table["top_percent"]) != (
        JOINT, OBJECT, "[picked_up, drop_requested)", percent
    ):
        raise ValueError("incompatible distance selection")
    result = {}
    for key in objects:
        entry = table["by_object"][key]
        value = entry["threshold_m"]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"no valid grasp threshold for {key}")
        result[key] = value
    return result


def collect_missing(args):
    """The simulator writes episode.json last. Only retry unfinished episodes."""
    from .offline_collect import collect

    keys = collection_objects(args.dataset_dir, None, None)
    pending = []
    for i in range(len(keys) * args.episodes_per_object):
        directory = args.output / f"episode_{i:06d}"
        path = directory / "episode.json"
        if not path.is_file():
            if directory.exists():
                # A cancelled save may have left just the compressed array.
                for name in ("episode.json.tmp", "trace.npz"):
                    (directory / name).unlink(missing_ok=True)
                directory.rmdir()
            pending.append(i)
            continue
        meta, _ = load_episode(path)
        expected = keys[i // args.episodes_per_object], i, args.seed + i, round(args.duration * 50)
        if (meta["reset"].get("randomization") != sample(args.seed + i)
                or (meta["object_key"], meta["episode_index"], meta["seed"], meta["transitions"]) != expected):
            raise ValueError(f"collection changed at {path}")
    if pending:
        collect(args, pending=pending)


def inventory(root, keys, count, cases=None):
    rows = {}
    for path in episodes(root):
        meta = read_json(path)
        i = meta["episode_index"]
        if (i in rows or path.parent.name != f"episode_{i:06d}" or meta["fps"] != 50
                or meta["label"] not in ("success", "failure") or not path.with_name("trace.npz").is_file()):
            raise ValueError(f"invalid episode: {path}")
        if cases is not None:
            case = cases[i]
            check_case(case, meta, path)
        rows[i] = meta
    if (set(rows) != set(range(count * len(keys)))
            or Counter(m["object_key"] for m in rows.values()) != {k: count for k in keys}):
        raise ValueError(f"incomplete collection in {root}")
    return rows


def placements(rows):
    return [dict(object_key=m["object_key"], seed=m["seed"], layout=m["reset"]["layout"],
                 randomization=m["reset"].get("randomization"),
                 object_initial=m["reset"]["object_initial"])
            for m in rows.values()]


def eval_metrics(rows, scores=None):
    groups = defaultdict(list)
    td_sums = {}
    for i, m in rows.items():
        groups[m["object_key"]].append(m)
        if scores is not None:
            path = scores[f"episode_{i:06d}"]["local_score"]
            with np.load(path, allow_pickle=False) as archive:
                td = archive["td_advantage"]
            if td.shape != (m["transitions"],) or not td.size or not np.isfinite(td).all():
                raise ValueError(f"invalid per-transition TD Advantage in {path}")
            td_sums[i] = float(td.sum(dtype=np.float64))

    def stats(group):
        n = sum(m["label"] == "success" for m in group)
        result = dict(episodes=len(group), successes=n, success_rate=n / len(group))
        if scores is not None:
            total = math.fsum(td_sums[m["episode_index"]] for m in group)
            result["mean_td_advantage"] = total / sum(m["transitions"] for m in group)
        return result

    return dict(**stats(rows.values()), by_object={k: stats(v) for k, v in groups.items()})


def filter_traces(inputs, output, limits, source_step, failures=None):
    """Flatten independent branches without overwriting equal source episode IDs."""
    import mujoco
    from .grasp_distance import episode_row

    @lru_cache(maxsize=2)
    def load_model(path):
        return mujoco.MjModel.from_binary_path(str(path))

    def counts():
        return dict(attempted=0, triggered=0, successes=0, measured=0, kept=0)

    by_object = {k: {mode: counts() for mode in inputs} for k in limits}
    triggered = set()
    totals = {mode: counts() for mode in inputs}
    output.mkdir()
    kept = 0
    for mode, root in inputs.items():
        seen = set()
        for path in episodes(root):
            meta = read_json(path)
            i, key = meta["episode_index"], meta["object_key"]
            if i in seen or path.parent.name != f"episode_{i:06d}":
                raise ValueError(f"duplicate or misnumbered episode {path}")
            seen.add(i)
            if failures is not None and (i not in failures or failures[i] != (key, meta["seed"])):
                raise ValueError(f"not a matching failed evaluation episode: {path}")
            stats = by_object[key][mode]
            stats["attempted"] += 1
            step = recovery_step(meta)
            if failures is not None:
                if step is None:  # offline_recovery also emits copies without a takeover
                    continue
                triggered.add(i)
                stats["triggered"] += 1
            if meta["label"] != "success":
                continue
            stats["successes"] += 1
            row = episode_row(path, load_model)
            if row["status"] != "measured":
                continue
            stats["measured"] += 1
            if not row["mean_distance_m"] < limits[key]:
                continue
            stats["kept"] += 1
            dest = output / f"episode_{kept:06d}"
            dest.mkdir()
            for record in (meta, meta.get("recovery", {})):
                for field in ("scene", "model", "checkpoint", "decoder", "initial_pose"):
                    if field in record:
                        record[field] = os.path.relpath((path.parent / record[field]).resolve(), dest)
            meta["pipeline_source"] = dict(
                input_step=source_step, input_episode=i, mode=mode, seed=meta["seed"],
                takeover_step=step, mean_distance_m=row["mean_distance_m"],
            )
            meta["episode_index"] = kept
            os.link(path.with_name("trace.npz"), dest / "trace.npz")
            atomic_json(dest / "episode.json", meta)
            kept += 1
        if failures is not None and seen != set(failures):
            raise ValueError(f"{mode}: expected {len(failures)} recovery results, found {len(seen)}")
        if seen:
            shutil.copyfile(root / "scene.json", output / "scene.json")
        for field in totals[mode]:
            totals[mode][field] = sum(obj[mode][field] for obj in by_object.values())
    for key, group in by_object.items():
        ids = {i for i, (obj, _) in (failures or {}).items() if obj == key}
        group["takeover_rate"] = len(triggered & ids) / len(ids) if ids else 0.0
    return dict(kept=kept, modes=totals, filter_by_object=by_object, triggered_episodes=len(triggered),
                takeover_rate=len(triggered) / len(failures) if failures else 0.0)


def audit_dataset(root, *, scores=None, check_movies=False):
    """Return ordered source/TD digests, independent of merged LeRobot indices."""
    import pyarrow.parquet as pq
    from .offline_merge import _episode_path

    info = read_json(root / "meta/info.json")
    sources = read_json(root / "meta/source_episodes.json")
    if (info["codebase_version"] != "v2.1" or info["fps"] != 50 or not sources
            or len(sources) != info["total_episodes"] or "td_advantage" not in info["features"]):
        raise ValueError(f"invalid training dataset: {root}")
    frames, digest, seen = 0, [], set()
    for i, row in enumerate(sources):
        key = (row["input_step"], row["input_episode"], row["mode"])
        if key in seen or row["episode_index"] != i or not (root / row["source"]).is_file():
            raise ValueError(f"missing or duplicate source {key}")
        seen.add(key)
        path = _episode_path(root, info, "data_path", i)
        td = pq.read_table(path, columns=["td_advantage"])["td_advantage"].to_numpy()
        movie = _episode_path(root, info, "video_path", i, video_key="observation.images.ego_view")
        if not movie.stat().st_size or len(td) < 40 or td.dtype != np.float32 or not np.isfinite(td).all():
            raise ValueError(f"invalid video or training signal at {path}")
        if check_movies:
            import av
            with av.open(str(movie)) as container:
                video = container.streams.video[0]
                if video.frames != len(td) or video.average_rate != 50:
                    raise ValueError(f"video/action mismatch: {movie}")
        k = row["takeover_step"]
        if row["mode"] == "demo":
            if k is not None or np.any(td):
                raise ValueError(f"nonzero demonstration: {path}")
        else:
            if not isinstance(k, int) or not 0 < k < len(td) or np.any(td[k:]):
                raise ValueError(f"unmasked recovery: {path}")
            if scores is not None:
                with np.load(scores / f"episode_{row['source_episode_index']:06d}.npz") as data:
                    if not np.array_equal(td, data["td_advantage"].astype(np.float32)):
                        raise ValueError(f"TD changed on export: {path}")
        digest.append(hashlib.sha256(repr(key).encode() + td.tobytes()).hexdigest())
        frames += len(td)
    if frames != info["total_frames"]:
        raise ValueError(f"frame count mismatch in {root}")
    return digest


def check_merge_contract(root):
    """Exercise the installed Parquet merger before starting a long collection."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from .offline_data import mask_recovery_advantage
    from .offline_merge import merge_datasets

    features = {k: dict(dtype="int64", shape=[1]) for k in ("episode_index", "index", "task_index")}
    features["td_advantage"] = dict(dtype="float32", shape=[1])
    info = dict(codebase_version="v2.1", robot_type="unitree_g1_sonic", fps=50, chunks_size=1000,
                total_episodes=1, features=features, data_path="data/chunk-000/{episode_index}.parquet")
    with TemporaryDirectory(prefix=".merge-check-", dir=root) as stage:
        path = Path(stage)
        for i in range(3):
            folder = path / str(i)
            meta = folder / "meta"
            meta.mkdir(parents=True)
            atomic_json(meta / "info.json", info)
            atomic_json(meta / "modality.json", {})
            (meta / "episodes.jsonl").write_text('{"episode_index":0,"length":3}\n')
            (meta / "tasks.jsonl").write_text('{"task_index":0,"task":"test"}\n')
            (meta / "episodes_stats.jsonl").write_text('{"episode_index":0,"stats":{}}\n')
            values = np.array([-i, -i, -i], dtype=np.float32)
            mask_recovery_advantage(values, i if i else None)
            columns = dict(episode_index=[0] * 3, index=[0, 1, 2], task_index=[0] * 3, td_advantage=values)
            target = folder / "data/chunk-000/0.parquet"
            target.parent.mkdir(parents=True)
            pq.write_table(pa.table(columns), target)
        merge_datasets(path / "0", path / "1", path / "first")
        merge_datasets(path / "first", path / "2", path / "second")
        for i, expected in enumerate(([0, 0, 0], [-1, 0, 0], [-2, -2, 0])):
            table = pq.read_table(path / f"second/data/chunk-000/{i}.parquet")
            if table["td_advantage"].to_pylist() != expected:
                raise ValueError("TD masking or historical score preservation failed")


if __name__ == "__main__":
    from gear_sonic.scripts.grail_offline import parser
    from .offline_export import export

    args = parser().parse_args()
    if args.command == "collect":
        collect_missing(args)
    elif args.command == "export":
        export(args, training_dataset=True)
    else:
        sys.exit("expected collect or export")
