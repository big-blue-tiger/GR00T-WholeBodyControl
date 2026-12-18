"""Run or resume the 10-object GRAIL / GR00T Recovery and AWBC loop.

python -m gear_sonic.scripts.grail_train_loop --dry-run
python -m gear_sonic.scripts.grail_train_loop --init
python -m gear_sonic.scripts.grail_train_loop
"""

import argparse
from contextlib import contextmanager
import csv
import fcntl
import json
import logging
import math
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import time
from uuid import uuid4

import yaml

from gear_sonic.scripts.grail_offline import DECODER_EXECUTABLE, parser as offline_parser
from gear_sonic.utils.grail import loop_data as data
from gear_sonic.utils.grail.assets import collection_objects
from gear_sonic.utils.grail.checkpoints import DEFAULT_CHECKPOINT
from gear_sonic.utils.grail.lab_scene import catalog, scene_digest
from gear_sonic.utils.grail.loop_runtime import LOG, ROOT, MemoryLimit, Runtime, memory_mib
from gear_sonic.utils.grail.offline_data import score_rows
from gear_sonic.utils.grail.offline_merge import merge_datasets
from gear_sonic.utils.grail.offline_render import digest_file
from gear_sonic.utils.grail.offline_task import DEFAULT_TASK_NAME, OFFLINE_TASKS
from gear_sonic.utils.grail.randomization import enabled
from gear_sonic.utils.grail.render_pipeline import atomic_json
from gear_sonic.utils.grail.rollout_manifest import (
    build_manifest, checkpoint_identity, json_digest, load_manifest, publish_manifest, read_json,
)

OFFLINE = "gear_sonic.scripts.grail_offline"
DATA = "gear_sonic.utils.grail.loop_data"
ROLLOUT = "gear_sonic.scripts.run_gr00t_rollout"
SCORER = "gear_sonic.scripts.score_grail_rollouts"
TRAINER = "gear_sonic.utils.grail.loop_trainer"
DEFAULT_ROOT = ROOT / "outputs/grail_lab100_10obj_100k"
GIB = 1024 ** 3


def allow_recovery_render_access(work):
    """Let the isolated renderer traverse private object directories copied from eval."""
    account = os.environ.get("GRAIL_RENDER_USER")
    if not account:
        return
    import pwd

    group = pwd.getpwnam(account).pw_gid
    for mode in ("score", "rules"):
        objects = work / f"recovery_{mode}" / "objects"
        if objects.is_symlink() or objects.parent.is_symlink():
            raise ValueError(f"Refusing symlinked recovery assets: {objects}")
        for scene in objects.glob("*/scene.json"):
            directory = scene.parent
            if directory.is_symlink():
                raise ValueError(f"Refusing symlinked recovery object: {directory}")
            if stat.S_IMODE(directory.stat().st_mode) == 0o700:
                os.chown(directory, -1, group, follow_symlinks=False)
                directory.chmod(0o710)


def defaults():
    repo = ROOT.parent / "Isaac-GR00T"
    conda = Path(sys.prefix).parent / "gr00t-n17/bin/python"
    if not conda.is_file():
        conda = Path("/opt/conda/envs/gr00t-n17/bin/python")
    return dict(
        assets=str(ROOT / "gear_sonic/data/grail/10obj"), objects=10, task=DEFAULT_TASK_NAME,
        gr00t_repo=str(repo), train_python=str(conda), base_model=str(repo / "models/GR00T-N1.7-3B"),
        grail_checkpoint=str(DEFAULT_CHECKPOINT), seed=20261214, duration=25, no_3dgs=True,
        randomize=enabled(), enable_recovery=True, calibration_episodes=20, top_percent=30,
        demo_episodes=200, eval_episodes=100,
        initial_steps=20000, round_steps=10000, total_steps=100000, save_steps=2500,
        batch_size=104, loader_workers=2, warmup_steps=2500, warmup_start_lr=1e-6,
        bc_lr=1e-4, awbc_lr=4e-5, decay_start_steps=60000, min_lr=1e-5,
        gpu=0, gpu_target_gib=45, grail_reserve_gib=30, grail_envs=32, cpu_workers=32,
        score_workers=24, eval_envs=2, eval_max=11, render_envs=2, render_max=15,
        port=5550, compile_policy=True, min_free_gib=20,
    )


def configuration(path, base=None):
    cfg = defaults() if base is None else base.copy()
    if path and path.exists():
        supplied = yaml.safe_load(path.read_text())
        if not isinstance(supplied, dict) or supplied.keys() - cfg.keys():
            raise ValueError(f"invalid configuration or unknown keys in {path}")
        cfg.update(supplied)
    for key, default in defaults().items():
        value = cfg[key]
        if type(default) is int:
            minimum = 0 if key in {"gpu", "grail_reserve_gib", "loader_workers", "seed", "min_free_gib"} else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"invalid {key}: {value}")
        elif type(default) is bool and type(value) is not bool:
            raise ValueError(f"expected true or false for {key}")
        elif type(default) is float and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
            raise ValueError(f"invalid {key}: {value}")
    if not cfg["warmup_steps"] < cfg["initial_steps"] <= cfg["decay_start_steps"]:
        raise ValueError("expected warmup_steps < initial_steps <= decay_start_steps")
    if not (cfg["warmup_start_lr"] <= cfg["bc_lr"] and cfg["min_lr"] <= cfg["awbc_lr"] <= cfg["bc_lr"]):
        raise ValueError("expected warmup_start_lr <= bc_lr and min_lr <= awbc_lr <= bc_lr")
    if (cfg["initial_steps"] > cfg["total_steps"] or cfg["top_percent"] > 100
            or cfg["grail_reserve_gib"] >= cfg["gpu_target_gib"] or cfg["port"] > 65535
            or cfg["eval_envs"] > cfg["eval_max"] or cfg["render_envs"] > cfg["render_max"]
            or cfg["duration"] * 50 < 40 or cfg["task"] not in OFFLINE_TASKS):
        raise ValueError("inconsistent step, sampling, task or resource settings")
    if cfg["seed"] + cfg["objects"] * (cfg["calibration_episodes"] + cfg["demo_episodes"]) >= 2**32:
        raise ValueError("collection seeds must fit in uint32")
    for key in ("assets", "gr00t_repo", "base_model", "grail_checkpoint", "train_python"):
        cfg[key] = str(Path(cfg[key]).expanduser().absolute())
    return cfg


def check_checkpoint(path, step, fingerprint=None):
    record = read_json(path / "loop.json")
    if (record["step"] != step or read_json(path / "trainer_state.json")["global_step"] != step
            or (fingerprint is not None and record["fingerprint"] != fingerprint)):
        raise ValueError(f"checkpoint does not match training job: {path}")
    files = ["config.json", "optimizer.pt", "scheduler.pt", "rng_state.pth",
             "processor_config.json", "statistics.json"]
    index = path / "model.safetensors.index.json"
    files.extend(set(read_json(index)["weight_map"].values()) if index.exists() else ["model.safetensors"])
    if any(not (path / name).is_file() or not (path / name).stat().st_size for name in files):
        raise ValueError(f"missing model, optimizer or processor files: {path}")
    return path


def training_target(start, cfg):
    return min(start + cfg["round_steps"], cfg["total_steps"]) if start else cfg["initial_steps"]


def summary(metrics, *, recovery=True):
    rows = []
    for path in sorted(metrics.glob("round_*[0-9].json")) + [metrics / "final.json"]:
        if not path.is_file():
            continue
        m = read_json(path)
        row = dict(
            phase=path.stem, input_step=m["input_step"], output_step=m["output_step"],
            episodes=m["episodes"], successes=m["successes"], success_rate=m["success_rate"],
        )
        if recovery:
            modes = m.get("modes", {})
            row.update(takeover_rate=m.get("takeover_rate", ""), triggered_episodes=m.get("triggered_episodes", ""),
                       score_kept=modes.get("score", {}).get("kept", ""),
                       rules_kept=modes.get("rules", {}).get("kept", ""),
                       kept=m.get("kept", ""))
        else:
            row["mean_td_advantage"] = m["mean_td_advantage"]
        rows.append(row)
    if rows:
        pending = metrics / "summary.csv.tmp"
        with pending.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(metrics / "summary.csv")


class Pipeline:
    def __init__(self, root, cfg):
        self.root, self.cfg = root, cfg
        self.lab_digest = scene_digest()
        self.assets = Path(cfg["assets"])
        self.keys = collection_objects(self.assets, None, None)
        if len(self.keys) != cfg["objects"]:
            raise ValueError(f"expected {cfg['objects']} prepared objects, found {len(self.keys)}")
        self.datasets = root / "datasets"
        self.metrics = root / "metrics"
        self.models = root / "checkpoints"
        self.work = root / "workspace"
        self.runtime = Runtime(cfg, self.work, root / "pipeline.log")
        self.train_batch = None
        if "GRAIL_TRAIN_BATCH_SIZE" in os.environ:
            self.train_batch = int(os.environ["GRAIL_TRAIN_BATCH_SIZE"])
            if self.train_batch < 1:
                raise ValueError("GRAIL_TRAIN_BATCH_SIZE must be positive")
        self.render_workers = None
        if "GRAIL_RENDER_WORKERS" in os.environ or os.environ.get("GRAIL_FIXED_RENDER_ENVS") == "1":
            self.render_workers = int(os.environ.get("GRAIL_RENDER_WORKERS", cfg["render_envs"]))
            if not 1 <= self.render_workers <= cfg["render_max"]:
                raise ValueError(f'GRAIL_RENDER_WORKERS must be between 1 and {cfg["render_max"]}')
        self.state_path = root / "state.json"
        self.state = None

    def preflight(self):
        import inspect
        from gear_sonic.utils.grail import grasp_distance, offline_collect, offline_export, offline_render

        cfg = self.cfg
        repo = Path(cfg["gr00t_repo"])
        expert = Path(cfg["grail_checkpoint"])
        for path in (DECODER_EXECUTABLE, expert, expert.with_name("config.yaml"),
                     Path(cfg["base_model"]) / "config.json", Path(cfg["train_python"]),
                     repo / "gr00t/experiment/launch_finetune.py"):
            if not path.is_file():
                raise FileNotFoundError(path)
        for fn, keyword in ((offline_collect.collect, "pending"), (offline_export.export, "training_dataset"),
                            (merge_datasets, "additional"), (build_manifest, "previous_cases")):
            if keyword not in inspect.signature(fn).parameters:
                raise RuntimeError(f"update {fn.__module__}, missing {keyword}")
        if (grasp_distance.JOINT != "right_hand_thumb_0_joint"
                or "active_render_envs" not in inspect.getsource(offline_render.render)):
            raise RuntimeError("update GRAIL grasp and render modules")
        checkpoint_identity(Path(cfg["base_model"]))
        required = ["learning_rate", "warmup_ratio", "inherit_checkpoint_normalization"]
        if cfg["enable_recovery"]:
            data.check_merge_contract(self.root)
            required.append("advantage_weighted_sft")
        with self.runtime.log.open("ab") as stream:
            subprocess.run([cfg["train_python"], "-c",
                            "from gr00t.configs.finetune_config import FinetuneConfig as C; "
                            "from gr00t.experiment.experiment import Gr00tTrainer; "
                            # GR00T's launch_finetune selects adamw_bnb_8bit.
                            "from bitsandbytes.optim import AdamW8bit; "
                            "from importlib.util import find_spec\n"
                            "if find_spec('deepspeed') is not None: import deepspeed\n"
                            f"assert all(hasattr(C, key) for key in {required!r})"],
                           cwd=repo, env=self.runtime.train_env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        used, free, total = memory_mib(cfg["gpu"])
        LOG.info("GPU used/free/total MiB %d/%d/%d", used, free, total)
        if self.runtime.explicit_limit:
            LOG.info("GPU sampled limit %d MiB", self.runtime.budget)
            if used > self.runtime.budget:
                raise MemoryLimit(f"GPU memory already above limit at {used} MiB")
        if total < self.runtime.budget:
            raise ValueError("gpu_target_gib exceeds device capacity")
        self.check_disk()

    def check_disk(self, extra=0):
        if shutil.disk_usage(self.root).free < (self.cfg["min_free_gib"] + extra) * GIB:
            raise OSError(f"insufficient disk space, need {self.cfg['min_free_gib'] + extra} GiB free")

    def save(self, **updates):
        self.state.update(updates)
        atomic_json(self.state_path, self.state)

    def stage(self, name):
        self.save(stage=name, status="running", error=None)
        LOG.info("round=%s step=%s stage=%s", self.state["round"], self.state["completed_steps"], name)
        self.check_disk()

    def open(self):
        for directory in (self.datasets, self.metrics, self.models, self.work):
            if directory.is_symlink():
                raise ValueError(f"expected a local run directory: {directory}")
            directory.mkdir(exist_ok=True)
        # Freeze inputs that determine episode identity, including the expert used for scoring.
        params = offline_parser().parse_args(["collect", "--output", str(self.work)])
        expert = Path(self.cfg["grail_checkpoint"])
        paths = [expert, expert.with_name("config.yaml"), params.decoder_model, params.initial_pose,
                 params.scene_config, params.robot_scene]
        for k in self.keys:
            paths.extend([self.assets / "object_obj" / k / "latest.json",
                          self.assets / "object_usd" / f"{k}.usd", self.assets / "bps" / f"{k}.npy"])
        identity = json_digest([self.cfg, self.keys, self.lab_digest, [digest_file(p) for p in paths]])
        if self.state_path.exists():
            self.state = read_json(self.state_path)
            if self.state["identity"] != identity:
                raise ValueError("configuration or assets changed, restore inputs or use a new --root")
        else:
            if any(any(p.iterdir()) for p in (self.datasets, self.metrics, self.models, self.work)):
                raise FileExistsError("refusing to adopt untracked output without state.json")
            self.state = dict(identity=identity, run_id=uuid4().hex, enable_recovery=self.cfg["enable_recovery"],
                              active=None, round=0, completed_steps=0,
                              global_step=0, datasets=[], published=[], concurrency={}, status="new")
            self.save(stage="init")
        self.maintain()

    def clear_work(self):
        marker = self.work / ".owner"
        if any(self.work.iterdir()):
            if not marker.is_file() or marker.read_text() != self.state["run_id"]:
                raise ValueError("refusing to remove unowned workspace")
            for path in self.work.iterdir():
                if path != marker:
                    if path.is_dir() and not path.is_symlink():
                        shutil.rmtree(path)
                    else:
                        path.unlink()
            marker.unlink()

    def maintain(self):
        marker = self.work / ".owner"
        if any(self.work.iterdir()) and (not marker.is_file() or marker.read_text() != self.state["run_id"]):
            raise ValueError("unexpected workspace contents")
        if not self.state["active"]:
            self.clear_work()
        if self.state["status"] != "complete":
            marker.write_text(self.state["run_id"])
        published = self.state["published"]
        if published:
            latest = self.models / "latest"
            path = check_checkpoint(self.models / f"checkpoint-{published[-1]}", published[-1])
            if latest.resolve() != path:
                tmp = self.models / ".latest.tmp"
                tmp.unlink(missing_ok=True)
                tmp.symlink_to(path.name)
                tmp.replace(latest)
            keep = {published[0], *published[-2:]}
            for step in set(published) - keep:
                old = self.models / f"checkpoint-{step}"
                if old.exists() and not old.is_symlink():
                    shutil.rmtree(old)
        summary(self.metrics, recovery=self.cfg["enable_recovery"])

    def begin(self, name, number):
        start = self.state["completed_steps"]
        model = self.models / f"checkpoint-{start}" if start else Path(self.cfg["base_model"])
        identity = checkpoint_identity(model) if name != "distance" else None
        if self.state["active"] is None:
            target = start if name == "final" else training_target(start, self.cfg)
            self.save(active=dict(name=name, start=start, target=target, seed=self.cfg["seed"] + number,
                                  input_model=identity),
                      round=number)
        active = self.state["active"]
        if active["name"] != name:
            raise ValueError(f"expected {name}, have pending {active['name']}")
        if active["input_model"] != identity:
            raise ValueError("input checkpoint changed within a round")
        return active

    def collect(self, label, count, seed):
        cfg = self.cfg
        root = self.work / label
        self.stage(f"collect_{label}")
        with self.runtime.grail():
            self.runtime.run(DATA, "collect", "--object-asset-dir", self.assets,
                             "--task-name", cfg["task"], "--episodes-per-object", count,
                             "--num-envs", min(cfg["grail_envs"], count * len(self.keys)),
                             "--cpu-workers", cfg["cpu_workers"], "--seed", seed, "--duration", cfg["duration"],
                             "--checkpoint", cfg["grail_checkpoint"], "--output", root)
        rows = data.inventory(root, self.keys, count)
        atomic_json(self.metrics / f"{label}_placements.json", data.placements(rows))
        return root

    def calibrate(self):
        from gear_sonic.utils.grail.grasp_distance import export_distance_selection, write_grasp_stats

        percent = self.cfg["top_percent"]
        snapshot = self.root / "distance_selection.json"
        report = self.metrics / "distance.json"
        if "threshold_digest" in self.state:
            if digest_file(snapshot) != self.state["threshold_digest"] or not report.is_file():
                raise ValueError("distance snapshot or statistics changed after calibration")
            return data.thresholds(read_json(snapshot), self.keys, percent)
        self.begin("distance", 0)
        for path in (snapshot, self.assets / snapshot.name, self.assets / "distance_selection" / snapshot.name):
            if not path.is_file():
                continue
            try:
                table = read_json(path)
                data.thresholds(table, self.keys, percent)
            except (KeyError, TypeError, ValueError) as error:
                LOG.warning("incompatible threshold table %s: %s", path, error)
                continue
            if not report.exists():
                atomic_json(report, {**table, "source": str(path)})
            break
        else:
            traces = self.collect("distance", self.cfg["calibration_episodes"], self.cfg["seed"])
            self.stage("distance_stats")
            result = write_grasp_stats(traces, percent)
            atomic_json(report, result)
            data.thresholds(result, self.keys, percent)
            export_distance_selection(self.assets, result)
            table = {k: result[k] for k in ("joint", "object_body", "interval", "top_percent")}
            table["by_object"] = {k: {f: v[f] for f in ("threshold_m", "measured", "selected")}
                                  for k, v in result["by_object"].items()}
        atomic_json(snapshot, table)
        self.save(active=None, threshold_digest=digest_file(snapshot))
        self.maintain()
        return data.thresholds(table, self.keys, percent)

    def adaptive(self, kind, count, command):
        # Change concurrency between completed jobs. On failure retry this job with --resume.
        cfg, profiles = self.cfg, self.state["concurrency"]
        if kind == "render" and self.render_workers is not None:
            workers = min(count, self.render_workers)
            while True:
                LOG.info("render workers=%d (fixed concurrency)", workers)
                try:
                    self.runtime.run(*command(workers), adaptive=True)
                    return
                except MemoryLimit:
                    if workers == 1 or not self.runtime.explicit_limit:
                        raise
                    workers -= 1
                    LOG.warning("retry render with %d workers after GPU memory pressure", workers)
        profile = profiles.setdefault(kind, dict(next=cfg[kind + "_envs"], ceiling=cfg[kind + "_max"]))
        n = min(count, profile["next"])
        while True:
            started = time.monotonic()
            try:
                peak = self.runtime.run(*command(n), adaptive=True)
            except (MemoryLimit, subprocess.CalledProcessError):
                if n == 1:
                    raise
                profile["ceiling"] = min(profile["ceiling"], n - 1)
                previous = profile.get("stable", n)
                n = previous if previous < n else max(1, n // 2)
                profile["next"] = n
                LOG.warning("retry %s with %d workers", kind, n)
                self.save()
                continue
            rate = count / max(time.monotonic() - started, 1e-3)
            if count >= profile["next"] and peak:
                best = profile.get("rate", 0)
                if rate < 0.9 * best and n > profile.get("stable", n):
                    profile["next"] = profile["stable"]
                    profile["ceiling"] = profile["stable"]
                else:
                    increase = peak * (1 + 1 / n) < self.runtime.budget
                    profile.update(stable=n, rate=rate, next=min(profile["ceiling"], n + int(increase)))
            LOG.info("%s workers=%d rate=%.3f episodes/s profile=%s", kind, n, rate, profile)
            self.save()
            return

    def manifest(self, active):
        path = self.metrics / f"{active['name']}_manifest.json"
        if not path.exists():
            if "manifest" in active:
                raise FileNotFoundError(path)
            args = offline_parser().parse_args(["collect", "--output", str(self.work)])
            args.dataset_dir = self.assets
            args.dataset = self.datasets / "demo"
            args.exclude_dataset = []
            args.seed = active["seed"]
            args.episodes_per_object = self.cfg["eval_episodes"]
            previous = [row for p in self.metrics.glob("*_placements.json") for row in read_json(p)]
            for old in sorted(self.metrics.glob("round_*_manifest.json")):
                previous.extend(load_manifest(old)["episodes"])
            publish_manifest(path, build_manifest(args, previous_cases=previous))
        manifest = load_manifest(path)
        digest = json_digest(manifest)
        if active.setdefault("manifest", digest) != digest:
            raise ValueError(f"evaluation manifest changed: {path}")
        self.save()
        return path, manifest["episodes"]

    def score(self, traces, output):
        self.runtime.run(SCORER, "--traces", traces, "--output", output, "--resume",
                         "--checkpoint", self.cfg["grail_checkpoint"], "--workers", self.cfg["score_workers"])
        rows = score_rows(output, traces)
        if set(rows) != {p.parent.name for p in data.episodes(traces)}:
            raise ValueError("incomplete scoring")
        for row in rows.values():
            if not row["local_score"].is_file():
                raise FileNotFoundError(row["local_score"])
        return rows

    def evaluate(self, active):
        cfg = self.cfg
        self.stage("final_eval" if active["name"] == "final" else "eval")
        manifest, cases = self.manifest(active)
        output = self.work / "eval"
        model = self.models / f"checkpoint-{active['start']}"

        def command(n):
            if output.exists() and not (output / "evaluation_run.json").exists():
                for name in (".rollout.lock", "evaluation_run.json.tmp"):
                    (output / name).unlink(missing_ok=True)
                output.rmdir()
            return [ROLLOUT, "--model-dir", model, "--object-asset-dir", self.assets,
                    "--expected-objects", len(self.keys), "--episode-manifest", manifest,
                    "--port", cfg["port"], "--inference-mode", "sync", "--num-envs", n,
                    "--duration", cfg["duration"], "--output", output,
                    *(["--no-3dgs"] if cfg["no_3dgs"] else []),
                    *(["--resume"] if (output / "evaluation_run.json").exists() else [])]

        with self.runtime.policy(model):
            self.adaptive("eval", len(cases), command)
        traces = output / "traces"
        rows = data.inventory(traces, self.keys, cfg["eval_episodes"], cases)
        if cfg["enable_recovery"]:
            result = data.eval_metrics(rows)
            if active["name"] != "final":
                self.stage("score_eval")
                self.score(traces, output / "gr00t_reward_value_scores")
                active["failures"] = [i for i, m in rows.items() if m["label"] == "failure"]
        else:
            self.stage("score_eval")
            result = data.eval_metrics(rows, self.score(traces, self.work / "scores"))
            LOG.info("evaluation step=%d success=%d/%d mean_td_advantage=%s", active["start"],
                     result["successes"], len(rows), result["mean_td_advantage"])
        active["eval"] = result
        self.save()

    def recover(self, active):
        run = self.work / "eval"
        failed = set(active["failures"])
        failures = {}
        for path in data.episodes(run / "traces"):
            meta = read_json(path)
            i = meta["episode_index"]
            if i in failed:
                if meta["label"] != "failure":
                    raise ValueError(f"successful source in failed set: {path}")
                failures[i] = (meta["object_key"], meta["seed"])
            elif meta["label"] == "success":
                shutil.rmtree(path.parent)
        if failed != set(failures):
            raise ValueError("failed evaluation traces missing")
        # The score manifest and failed states suffice for both takeovers.
        shutil.rmtree(run / "renders", ignore_errors=True)
        roots = {mode: self.work / f"recovery_{mode}" for mode in ("score", "rules")}
        if failures:
            selected = [v for i in sorted(failed) for v in ("--episode", i)]
            with self.runtime.grail():
                for mode, root in roots.items():
                    self.stage(f"recovery_{mode}")
                    self.runtime.run(OFFLINE, "recovery", "--run-dir", run, "--takeover-mode", mode,
                                     "--output-dir", root, "--resume", "--checkpoint", self.cfg["grail_checkpoint"],
                                     "--num-envs", min(self.cfg["grail_envs"], len(failed)),
                                     "--cpu-workers", self.cfg["cpu_workers"], *selected)
        return roots, failures

    def prepare_dataset(self, active):
        demo = active["name"] == "demo"
        filtered = self.work / "filtered"
        if "filtered" not in active:
            if demo:
                seed = self.cfg["seed"] + len(self.keys) * self.cfg["calibration_episodes"]
                inputs = {"demo": self.collect("demo", self.cfg["demo_episodes"], seed)}
                failures = None
            else:
                if "eval" not in active:
                    self.evaluate(active)
                inputs, failures = self.recover(active)
            self.stage("filter")
            if filtered.exists():
                shutil.rmtree(filtered)
            result = data.filter_traces(inputs, filtered, self.limits, active["start"], failures)
            if demo and not result["kept"]:
                atomic_json(self.metrics / "demo.json", result)
                raise ValueError("no valid demonstration, cannot start BC")
            active["filtered"] = result
            self.save()

        count = active["filtered"]["kept"]
        if count:
            name = "demo" if demo else f"recovery_{self.state['round']:02d}"
            destination = self.datasets / name
            scores = None if demo else self.work / "scores"
            if not destination.exists():
                if scores:
                    self.stage("score_recovery")
                    self.score(filtered, scores)
                self.stage("render")
                if not demo:
                    allow_recovery_render_access(self.work)
                renders = self.work / "renders"
                self.adaptive("render", count, lambda n: [
                    OFFLINE, "render", "--traces", filtered, "--output", renders, "--resume",
                    "--render-envs", self.cfg["render_max"], "--active-render-envs", n,
                    *(["--no-3dgs"] if self.cfg["no_3dgs"] else []),
                ])
                self.stage("export")
                staged = self.work / "export"
                if not staged.exists():
                    self.runtime.run(DATA, "export", "--traces", filtered, "--renders", renders,
                                     "--labels", "success" if demo else "recovery-success", "--output", staged,
                                     *(["--value-scores", scores] if scores else []))
                staged.rename(destination)
            digests = data.audit_dataset(destination, scores=scores, check_movies=True)
            if len(digests) != count:
                raise ValueError("exported episode count differs from accepted trajectories")
            self.state["datasets"].append(dict(name=name, digest=json_digest(digests)))
        active["data_ready"] = True
        self.save()

    def mix(self):
        self.stage("merge" if self.cfg["enable_recovery"] else "audit_dataset")
        if not self.cfg["enable_recovery"] and len(self.state["datasets"]) != 1:
            raise ValueError("BC requires the original demo dataset only")
        roots, expected = [], []
        for record in self.state["datasets"]:
            root = self.datasets / record["name"]
            hashes = data.audit_dataset(root)
            if json_digest(hashes) != record["digest"]:
                raise ValueError(f"stored TD or provenance changed: {root}")
            expected.extend(hashes)
            roots.append(root)
        if not roots or roots[0].name != "demo":
            raise ValueError("initial dataset not registered")
        if len(roots) == 1:
            return roots[0], json_digest(expected)
        mixed = self.work / "mixed_dataset"
        if not mixed.exists():
            merge_datasets(roots[0], roots[1], mixed, additional=roots[2:], link_videos=True)
        if data.audit_dataset(mixed) != expected:
            raise ValueError("historical TD or episode order changed on merge")
        return mixed, json_digest(expected)

    def train(self, active, dataset, digest):
        start, target = active["start"], active["target"]
        self.stage("train_awbc" if start and self.cfg["enable_recovery"] else "train_bc")
        output = self.work / "training"
        output.mkdir(exist_ok=True)
        final = self.models / f"checkpoint-{target}"
        resume = self.models / f"checkpoint-{start}" if start else None
        current = start
        for marker in output.glob("checkpoint-*/loop.json"):
            step = int(marker.parent.name.split("-")[1])
            if current < step <= target:
                resume, current = marker.parent, step
        if final.exists():
            resume, current = final, target

        # FrameStream skips consumed batches, so their size must survive both
        # interrupted rounds and the continuous no-recovery stream across rounds.
        configured = self.cfg["batch_size"]
        batch = self.train_batch or configured
        if resume is not None:
            saved_batch = read_json(resume / "loop.json").get("batch_size", configured)
            if type(saved_batch) is not int or saved_batch < 1:
                raise ValueError(f"invalid checkpoint batch size at {resume}")
            if self.train_batch is not None and self.train_batch != saved_batch:
                raise ValueError(f"GRAIL_TRAIN_BATCH_SIZE must match checkpoint batch size {saved_batch}")
            batch = saved_batch
        identity = [self.state["identity"], self.state["threshold_digest"], active["input_model"],
                    start, target, digest]
        if batch != configured:
            identity.append({"batch_size": batch})
        fingerprint = json_digest(identity)
        LOG.info("training batch_size=%d configured=%d step=%d target=%d", batch, configured, current, target)
        if current > start:
            check_checkpoint(resume, current, fingerprint)
            if resume == final:
                return final
        if current < target:
            self.check_disk(extra=32)
            job = dict(fingerprint=fingerprint, settings=dict(self.cfg, batch_size=batch),
                       output=str(output), dataset=str(dataset),
                       start=start, target=target, step=current, resume=str(resume) if resume else None)
            path = self.work / "training_job.json"
            atomic_json(path, job)

            def record_progress():
                steps = [int(p.parent.name.split("-")[1]) for p in output.glob("checkpoint-*/loop.json")]
                if steps and max(steps) > self.state["global_step"]:
                    self.save(global_step=max(steps))

            self.runtime.run(TRAINER, path, training=True, on_tick=record_progress)
        saved = check_checkpoint(output / final.name, target, fingerprint)
        saved.rename(final)
        return final

    def commit(self, active):
        start, target = active["start"], active["target"]
        record = dict(input_step=start, output_step=target, seed=active["seed"],
                      **active.get("eval", {}), **active.get("filtered", {}))
        atomic_json(self.metrics / f"{active['name']}.json", record)
        if active["name"] == "final":
            self.save(active=None, stage="done", status="complete", error=None)
        else:
            self.state["published"].append(target)
            self.save(active=None, completed_steps=target, global_step=target, stage="committed")
        self.maintain()

    def train_round(self, name, number):
        active = self.begin(name, number)
        if name != "demo" and not self.cfg["enable_recovery"]:
            if "eval" not in active:
                self.evaluate(active)
        elif not active.get("data_ready"):
            self.prepare_dataset(active)
        if not active.get("traces_released"):
            self.clear_work()
            (self.work / ".owner").write_text(self.state["run_id"])
            active["traces_released"] = True
            self.save()
        dataset, digest = self.mix()
        self.train(active, dataset, digest)
        self.commit(active)

    def run(self):
        """Only a committed checkpoint can start an evaluation or a new round."""
        self.open()
        if self.state["status"] == "complete":
            LOG.info("already complete")
            return
        try:
            self.limits = self.calibrate()
            if not self.state["published"]:
                self.train_round("demo", 0)
            while self.state["completed_steps"] < self.cfg["total_steps"]:
                number = len(self.state["published"])
                self.train_round(f"round_{number:02d}", number)
            active = self.begin("final", len(self.state["published"]))
            if "eval" not in active:
                self.evaluate(active)
            self.commit(active)
        except BaseException as error:
            # An operation could have failed between an in-memory edit and its journal commit.
            self.state = read_json(self.state_path)
            if self.state["status"] != "complete":
                self.save(status="interrupted", error=repr(error))
            raise


@contextmanager
def run_lock(root):
    # Lock the directory itself, leaving no lock file to remove during cleanup.
    descriptor = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(descriptor)


def main(*, default_root=DEFAULT_ROOT, base=None, description=__doc__):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--config", type=Path, help="initial YAML overrides, frozen after the first run")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--init", action="store_true", help="write config.yaml only")
    actions.add_argument("--check", action="store_true", help="check runtime dependencies and resources only")
    actions.add_argument("--dry-run", action="store_true", help="preview steps without writing or starting workers")
    args = parser.parse_args()
    root = args.root.resolve()
    path = root / "config.yaml"
    if args.config and not args.config.is_file():
        parser.error(f"missing config: {args.config}")
    base = defaults() if base is None else base
    stored = configuration(path, base) if path.exists() else None
    cfg = configuration(args.config, base) if args.config else (stored or base)
    if stored and stored != cfg:
        parser.error("existing run has different settings")
    if "GRAIL_RANDOMIZE" in os.environ and enabled() != cfg["randomize"]:
        parser.error("GRAIL_RANDOMIZE conflicts with randomize in the experiment config")
    os.environ["GRAIL_RANDOMIZE"] = str(int(cfg["randomize"]))
    state = root / "state.json"
    recovery = base["enable_recovery"]
    if cfg["enable_recovery"] != recovery or (state.is_file() and read_json(state).get("enable_recovery") != recovery):
        parser.error("experiment mode does not match this entry point, use the matching command or a new --root")
    if args.dry_run:
        Pipeline(root, cfg)
        targets = [cfg["initial_steps"]]
        while targets[-1] < cfg["total_steps"]:
            targets.append(training_target(targets[-1], cfg))
        print(yaml.safe_dump(dict(root=str(root), **cfg, lab_layouts=len(catalog()), checkpoints=targets,
                                 evaluation_episodes=len(targets) * cfg["objects"] * cfg["eval_episodes"]),
                             sort_keys=False))
        return
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        if not path.exists():
            tmp = path.with_suffix(".yaml.tmp")
            tmp.write_text(yaml.safe_dump(cfg, sort_keys=False))
            tmp.replace(path)
        if args.init:
            print(path)
            return
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            handlers=[logging.StreamHandler(), logging.FileHandler(root / "pipeline.log")])

        def stop(signum, frame):
            raise KeyboardInterrupt(f"received signal {signum}")

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGHUP, stop)
        try:
            pipeline = Pipeline(root, cfg)
            pipeline.preflight()
            if not args.check:
                pipeline.run()
            LOG.info("completed")
        except BaseException:
            LOG.exception("pipeline stopped")
            raise


if __name__ == "__main__":
    main()
