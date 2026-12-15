"""Combine LeRobot v2.1 GRAIL exports for GR00T Advantage-weighted BC."""

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .offline_export import write_gr00t_stats

TD_ADVANTAGE = "td_advantage"


def _read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_rows(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def _episode_path(root, info, pattern_key, episode_index, **kwargs):
    return root / info[pattern_key].format(
        episode_chunk=episode_index // info["chunks_size"], episode_index=episode_index, **kwargs
    )


def _column_stats(values):
    return dict(
        min=[values.min().item()], max=[values.max().item()], mean=[values.mean().item()],
        std=[values.std().item()], count=[len(values)],
    )


def _merge_episodes(root, info, output, output_info, schema, tasks, episodes, episode_stats, sources,
                    frame_offset, *, link_videos=False):
    meta = root / "meta"
    task_map = {}
    for row in _read_rows(meta / "tasks.jsonl"):
        task_map[row["task_index"]] = tasks.setdefault(row["task"], len(tasks))
    stats = {row["episode_index"]: row["stats"] for row in _read_rows(meta / "episodes_stats.jsonl")}
    source_path = meta / "source_episodes.json"
    source_map = {}
    if source_path.exists():
        source_map = {row["episode_index"]: row for row in json.loads(source_path.read_text())}
    input_episodes = sorted(_read_rows(meta / "episodes.jsonl"), key=lambda row: row["episode_index"])
    if len(input_episodes) != info["total_episodes"] or len(
        {row["episode_index"] for row in input_episodes}
    ) != len(input_episodes):
        raise ValueError(f"episode counts do not match metadata in {root}")

    video_keys = [key for key, feature in info["features"].items() if feature["dtype"] == "video"]
    for episode in input_episodes:
        old_index = episode["episode_index"]
        new_index = len(episodes)
        path = _episode_path(root, info, "data_path", old_index)
        table = pq.read_table(path)
        length = table.num_rows
        if length == 0 or length != episode["length"]:
            raise ValueError(f"Parquet row count does not match episode metadata: {path}")

        columns = {
            "episode_index": np.full(length, new_index, dtype=np.int64),
            "index": np.arange(frame_offset, frame_offset + length, dtype=np.int64),
            "task_index": np.fromiter(
                (task_map[index] for index in table["task_index"].to_pylist()), dtype=np.int64, count=length
            ),
        }
        # Only the initial unscored demonstrations need a new column. Previous
        # mixtures already contain both D0 zeros and every recovery's own scores.
        if TD_ADVANTAGE not in info["features"]:
            if TD_ADVANTAGE in table.column_names:
                raise ValueError(f"undeclared {TD_ADVANTAGE} in {path}")
            columns[TD_ADVANTAGE] = np.zeros(length, dtype=np.float32)
        elif TD_ADVANTAGE in table.column_names:
            advantage = table[TD_ADVANTAGE]
            if advantage.type != pa.float32() or not np.isfinite(advantage.to_numpy()).all():
                raise ValueError(f"expected finite float32 {TD_ADVANTAGE} in {path}")
        else:
            raise ValueError(f"missing {TD_ADVANTAGE} in {path}")

        merged_table = pa.Table.from_arrays(
            [columns[field.name] if field.name in columns else table[field.name] for field in schema],
            schema=schema,
        )
        destination = _episode_path(output, output_info, "data_path", new_index)
        destination.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(merged_table, destination)
        for key in video_keys:
            source_video = _episode_path(root, info, "video_path", old_index, video_key=key)
            destination_video = _episode_path(output, output_info, "video_path", new_index, video_key=key)
            destination_video.parent.mkdir(parents=True, exist_ok=True)
            if link_videos:
                os.link(source_video, destination_video)
            else:
                shutil.copy2(source_video, destination_video)

        updated_stats = dict(stats[old_index])
        updated_stats.update({name: _column_stats(values) for name, values in columns.items()})
        episode_stats.append(dict(episode_index=new_index, stats=updated_stats))
        episodes.append(dict(episode, episode_index=new_index))
        origin = dict(source_map.get(old_index, {}))
        if origin.get("source"):
            origin["source"] = str(root / origin["source"])
        sources.append(dict(origin, episode_index=new_index,
                            source_dataset=str(root), source_dataset_episode_index=old_index))
        frame_offset += length
    return frame_offset


def merge_datasets(demo_dataset, recovery_dataset, output, *, additional=(), link_videos=False):
    """Append a recovery round to unscored D0 or a previously scored mixture."""
    demo_dataset = Path(demo_dataset).resolve()
    recovery_dataset = Path(recovery_dataset).resolve()
    output = Path(output)
    inputs = [demo_dataset, recovery_dataset, *(Path(p).resolve() for p in additional)]
    if len(set(inputs)) != len(inputs):
        raise ValueError("a dataset may only be merged once")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"use a new dataset output directory: {output}")

    demo_info = json.loads((demo_dataset / "meta/info.json").read_text())
    recovery_info = json.loads((recovery_dataset / "meta/info.json").read_text())
    for key in ("codebase_version", "robot_type", "fps"):
        if demo_info[key] != recovery_info[key]:
            raise ValueError(f"dataset {key} differs between {demo_dataset} and {recovery_dataset}")
    if recovery_info["codebase_version"] != "v2.1" or recovery_info["robot_type"] != "unitree_g1_sonic":
        raise ValueError("expected LeRobot v2.1 SONIC datasets")
    if min(demo_info["total_episodes"], recovery_info["total_episodes"]) < 1:
        raise ValueError("both input datasets must contain episodes")

    demo_features = dict(demo_info["features"])
    if TD_ADVANTAGE in demo_features:
        previous = demo_features.pop(TD_ADVANTAGE)
        if previous.get("dtype") != "float32" or previous.get("shape") != [1]:
            raise ValueError(f"previous dataset must declare scalar float32 {TD_ADVANTAGE}")
    recovery_features = dict(recovery_info["features"])
    advantage_feature = recovery_features.pop(TD_ADVANTAGE, {})
    if advantage_feature.get("dtype") != "float32" or advantage_feature.get("shape") != [1]:
        raise ValueError(f"recovery dataset must declare scalar float32 {TD_ADVANTAGE}")
    if demo_features != recovery_features:
        raise ValueError("demonstration and recovery dataset features differ")
    modality = json.loads((recovery_dataset / "meta/modality.json").read_text())
    if json.loads((demo_dataset / "meta/modality.json").read_text()) != modality:
        raise ValueError("demonstration and recovery dataset modalities differ")

    first_episode = _read_rows(recovery_dataset / "meta/episodes.jsonl")[0]["episode_index"]
    schema = pq.read_schema(_episode_path(recovery_dataset, recovery_info, "data_path", first_episode))
    expected_columns = {key for key, value in recovery_info["features"].items() if value["dtype"] != "video"}
    if set(schema.names) != expected_columns or schema.field(TD_ADVANTAGE).type != pa.float32():
        raise ValueError("recovery Parquet schema does not match its declared features")

    tasks, episodes, episode_stats, sources = {}, [], [], []
    output_info = dict(recovery_info)
    output_info.pop("script_config", None)
    output_info.pop("discarded_episode_indices", None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".lerobot-merge-", dir=output.parent) as temporary:
        dataset = Path(temporary) / "dataset"
        meta = dataset / "meta"
        meta.mkdir(parents=True)
        total_frames = 0
        for index, root in enumerate(inputs):
            info = json.loads((root / "meta/info.json").read_text())
            if index >= 2:
                keys = ("codebase_version", "robot_type", "fps", "features")
                if (any(info[key] != recovery_info[key] for key in keys) or info["total_episodes"] < 1
                        or json.loads((root / "meta/modality.json").read_text()) != modality):
                    raise ValueError(f"incompatible recovery dataset: {root}")
            total_frames = _merge_episodes(
                root, info, dataset, output_info, schema, tasks, episodes, episode_stats, sources,
                total_frames, link_videos=link_videos,
            )
        total_episodes = len(episodes)
        total_chunks = (total_episodes - 1) // output_info["chunks_size"] + 1
        video_keys = sum(feature["dtype"] == "video" for feature in recovery_features.values())
        output_info.update(total_episodes=total_episodes, total_frames=total_frames, total_tasks=len(tasks),
                           total_videos=total_episodes * video_keys, total_chunks=total_chunks,
                           splits={"train": f"0:{total_episodes}"})
        (meta / "info.json").write_text(json.dumps(output_info, indent=2) + "\n")
        (meta / "modality.json").write_text(json.dumps(modality, indent=2) + "\n")
        (meta / "source_episodes.json").write_text(json.dumps(sources, indent=2) + "\n")
        _write_rows(meta / "episodes.jsonl", episodes)
        _write_rows(meta / "episodes_stats.jsonl", episode_stats)
        _write_rows(meta / "tasks.jsonl", (dict(task_index=index, task=task) for task, index in tasks.items()))
        write_gr00t_stats(dataset)
        dataset.rename(output)
    print(f"[Merge] {demo_info['total_episodes']} existing episodes + {total_episodes - demo_info['total_episodes']} "
          f"recovery episodes, {total_frames} frames -> {output}", flush=True)
