"""Replay saved trajectories in independent Isaac processes and encode aligned videos."""

from functools import cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from gear_sonic.utils.mujoco_sim import gemini336l
from .lab_scene import check_layout, scene_digest

VISUAL_CONFIG = dict(
    width=gemini336l.WIDTH,
    height=gemini336l.HEIGHT,
    fps=50,
    renderer="RaytracedLighting",
    rt_subframes=1,
    anti_aliasing=0,
    codec="libx264",
    crf=18,
    preset="fast",
    pix_fmt="yuv420p",
)


def kit_environment():
    environment = os.environ.copy()
    for key, value in (
        ("__NV_PRIME_RENDER_OFFLOAD", "1"),
        ("__GLX_VENDOR_LIBRARY_NAME", "nvidia"),
        ("__VK_LAYER_NV_optimus", "NVIDIA_only"),
        ("OMP_NUM_THREADS", "1"),
        ("OPENBLAS_NUM_THREADS", "1"),
    ):
        environment.setdefault(key, value)
    return environment


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_fingerprint(path, *, digest=digest_file):
    path = Path(path)
    meta = json.loads(path.read_text())
    # Labels and task text do not change pixels; dynamics and visual inputs do.
    inputs = {"episode_index": meta["episode_index"], "transitions": meta["transitions"],
              "layout": check_layout(meta["reset"]["layout"]), "randomization": meta["reset"].get("randomization")}
    for key, filename in [
        ("trace", "trace.npz"),
        ("scene", meta["scene"]),
        ("model", meta["model"]),
    ]:
        inputs[key] = digest((path.parent / filename).resolve())
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def config_fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def pending_episodes(paths, output, fingerprints, render_fingerprint, *, overwrite=False, resume=False):
    pending = []
    for path in paths:
        destination = output / path.parent.name
        video = destination / "ego_view.mp4"
        marker = destination / "render.json"
        if resume and video.is_file() and (destination / "frames.npz").is_file() and marker.is_file():
            try:
                result = json.loads(marker.read_text())
            except json.JSONDecodeError:
                result = {}
            reset = json.loads(path.read_text())["reset"]
            if (result.get("source_fingerprint") == fingerprints[str(path)]
                    and result.get("render_fingerprint") == render_fingerprint
                    and result.get("layout") == reset["layout"]
                    and result.get("randomization") == reset.get("randomization")):
                continue
        if video.exists() and not (overwrite or resume):
            raise FileExistsError(f"Video already exists: {video}; use --resume, --overwrite, or a new --output")
        pending.append(path)
    return pending


def gpu_info():
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,driver_version",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(
            "GPU unavailable; run in the GPU-enabled gr00t-sim environment:\n" + result.stderr
        )
    name, total, used, driver = result.stdout.splitlines()[0].split(", ")
    return dict(name=name, total_mib=int(total), used_mib=int(used), driver=driver)


def run_children(jobs, directory, name):
    """Optionally put Kit on a separate per-user inotify quota in root containers."""
    cpu_limit = os.environ.get("GRAIL_RENDER_CPUS_PER_WORKER")
    if cpu_limit is not None:
        width = int(cpu_limit)
        allowed = sorted(os.sched_getaffinity(0))
        if width < 1 or width * len(jobs) > len(allowed):
            raise ValueError(
                f"GRAIL_RENDER_CPUS_PER_WORKER={width} must be positive and fit "
                f"{len(jobs)} workers on {len(allowed)} available logical CPUs"
            )
        jobs = [dict(job, cpu_ids=allowed[i * width:(i + 1) * width])
                for i, job in enumerate(jobs)]
    account = os.environ.get("GRAIL_RENDER_USER")
    if not account:
        if os.environ.get("GRAIL_RENDER_SHADER_CACHE"):
            raise ValueError("GRAIL_RENDER_SHADER_CACHE requires GRAIL_RENDER_USER")
        return _run_children(jobs, directory, name, kit_environment(), {})

    import pwd
    from .render_pipeline import atomic_json

    user = pwd.getpwnam(account)
    if os.geteuid() != 0 or user.pw_uid == 0:
        raise ValueError("GRAIL_RENDER_USER requires a root supervisor and a non-root worker account")
    credentials = dict(user=user.pw_uid, group=user.pw_gid, extra_groups=[])
    directory.mkdir(parents=True, exist_ok=True)
    # Keep configs, logs, and the output root under supervisor control. Only
    # pending episodes need writable directories for atomic file replacement.
    for job in jobs:
        for episode in job["episodes"]:
            destination = directory / Path(episode).parent.name
            destination.mkdir(exist_ok=True)
            if destination.is_symlink():
                raise ValueError(f"Refusing symlinked render destination: {destination}")
            os.chown(destination, user.pw_uid, user.pw_gid, follow_symlinks=False)
            for temporary in ("ego_view.partial.mp4", "frames.partial.npz", "render.json.tmp"):
                (destination / temporary).unlink(missing_ok=True)

    with TemporaryDirectory(prefix="grail-kit-", dir="/tmp") as home:
        portable = Path(home) / "kit"
        portable.mkdir()
        os.chown(portable, user.pw_uid, user.pw_gid)
        os.chown(home, user.pw_uid, user.pw_gid)
        environment = kit_environment()
        environment.pop("GRAIL_ISAAC_PORTABLE_ROOT", None)
        environment.update(
            HOME=home, USER=account, LOGNAME=account, TMPDIR=home,
            XDG_CACHE_HOME=f"{home}/.cache", HF_HOME=f"{home}/.cache/huggingface",
            GRAIL_KIT_PORTABLE_ROOT=str(portable),
        )
        isolated = [dict(job, scratch=home) for job in jobs]
        _run_children(isolated, directory, name, environment, credentials)
        for job in jobs:
            metrics = f'worker_metrics_{job["worker_index"]}.json'
            atomic_json(directory / metrics, json.loads((Path(home) / metrics).read_text()))


def _run_children(jobs, directory, name, environment, credentials):
    """Monitor every worker, and terminate the entire group on any failure."""
    import signal

    stagger = int(environment.get("GRAIL_RENDER_STAGGER_SECONDS", 0))
    if stagger < 0:
        raise ValueError("GRAIL_RENDER_STAGGER_SECONDS must be nonnegative")
    processes = []
    failed = True
    directory.mkdir(parents=True, exist_ok=True)
    try:
        next_start = time.monotonic()
        while True:
            # Keep monitoring earlier workers during staggered Kit startup.
            for index, process in enumerate(processes):
                if process.poll() not in (None, 0):
                    raise RuntimeError(
                        f'Isaac worker failed; see {directory / f"{name}_{index}.log"}'
                    )
            index = len(processes)
            if index == len(jobs) and all(process.returncode == 0 for process in processes):
                break
            if index == len(jobs) or time.monotonic() < next_start:
                time.sleep(0.2)
                continue
            job = jobs[index]
            config = directory / f"{name}_{index}.json"
            config.write_text(json.dumps(job))
            if credentials:
                os.chown(config, -1, credentials["group"])
                config.chmod(0o640)
            with (directory / f"{name}_{index}.log").open("w") as log:
                processes.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "gear_sonic.utils.grail.offline_render",
                            str(config),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=environment,
                        start_new_session=True,
                        **credentials,
                    )
                )
            next_start = time.monotonic() + stagger
            if stagger:
                print(f"[OfflineRender] launched worker {index + 1}/{len(jobs)} (stagger {stagger}s)", flush=True)
        failed = False
    finally:
        for process in processes:
            if failed or process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def scene_assets(scene_path, *, no_3dgs=False):
    """Resolve scene-relative assets and dataset-relative object dependencies."""
    from gear_sonic.utils.mujoco_sim.isaac_background import render_scene_config

    scene = json.loads(scene_path.read_text())
    manifest = scene["manifest"]
    source = scene_path.parent / manifest["source"]
    dataset = source.parent.parent  # object_usd/<object-key>.usd
    dependencies = [dataset / name for name in manifest["dependencies"]]
    background = render_scene_config(scene["config"], no_3dgs=no_3dgs)
    if not background or not background.get("lab100"):
        raise ValueError(f"Lab100 scene required: {scene_path}")
    return source, dependencies, background


def isaac_versions():
    """Identify a pip installation or the standalone Isaac Sim bundle without starting Kit."""
    from importlib import metadata, util

    try:
        return {name: metadata.version(name)
                for name in ("isaacsim", "isaacsim-kernel", "isaacsim-replicator")}
    except metadata.PackageNotFoundError:
        spec = util.find_spec("isaacsim")
        if not spec or not spec.origin:
            raise
        # Standalone layout: <root>/python_packages/isaacsim/__init__.py
        packages = Path(spec.origin).resolve().parent.parent
        version = packages.parent / "VERSION"
        if packages.name != "python_packages" or not version.is_file():
            raise
        build = version.read_text().strip()
        if not build:
            raise ValueError(f"Empty Isaac Sim build identifier in {version}")
        return {"isaacsim-standalone": build}


def render_identity(paths, requested, encode_workers, gpu, *, no_3dgs=False):
    """Fingerprint assets and implementation without launching a renderer."""

    from gear_sonic.utils.mujoco_sim.isaac_background import occlusion_proxy_path, uses_layered_rendering

    scene_paths = sorted({
        (path.parent / json.loads(path.read_text())["scene"]).resolve() for path in paths
    })
    scene_root = scene_paths[0].parent
    assets = {Path(__file__).parents[2] / "data/robots/g1/g1_43dof_s3.usda"}
    for scene_path in scene_paths:
        source, dependencies, background = scene_assets(scene_path, no_3dgs=no_3dgs)
        assets.update(path.resolve() for path in [source, *dependencies])
        if background and background.get("enabled"):
            assets.add(Path(background["asset_path"]).resolve())
        if uses_layered_rendering(background):
            assets.add(occlusion_proxy_path(background).resolve())
    scene_hashes = {os.path.relpath(p, scene_root): digest_file(p) for p in scene_paths}
    visual_dir = Path(__file__).parents[1] / "mujoco_sim"
    implementation = [
        Path(__file__), Path(__file__).with_name("render_pipeline.py"), Path(__file__).with_name("randomization.py"),
        *(visual_dir / name for name in (
            "isaac_visual.py", "isaac_background.py", "scene_visual.py", "render_worker.py", "isaac_renderer.kit",
            "gemini336l.py", "lab_appearance.py",
        )),
    ]
    return dict(
        lab100=scene_digest(), gpu=gpu["name"],
        memory=gpu["total_mib"],
        driver=gpu["driver"],
        isaac_versions=isaac_versions(),
        python=sys.prefix,
        scene=next(iter(scene_hashes.values())) if len(scene_hashes) == 1 else scene_hashes,
        config=dict(VISUAL_CONFIG, no_3dgs=no_3dgs),
        requested=requested,
        encode_workers=encode_workers,
        assets={os.path.relpath(p, scene_root): digest_file(p) for p in assets},
        implementation={str(p): digest_file(p) for p in implementation},
    )


def render(args):
    from .offline_data import episodes
    from .render_pipeline import atomic_json

    started = time.perf_counter()
    paths = [p.resolve() for p in episodes(args.traces)]
    if not paths:
        raise ValueError("no complete episodes to render")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not (args.overwrite or args.resume):
        for path in paths:
            video = output / path.parent.name / "ego_view.mp4"
            if video.exists():
                raise FileExistsError(f"Video already exists: {video}; use --resume, --overwrite, or a new --output")
    gpu = gpu_info()
    selected = dict(mode="isolated", envs=1, processes=min(args.render_envs, len(paths)))
    identity = render_identity(paths, args.render_envs, args.encode_workers, gpu, no_3dgs=args.no_3dgs)
    config = dict(identity["config"], **selected, selection_key=config_fingerprint(identity))
    fingerprint = config_fingerprint(config)
    atomic_json(output / "render_selection.json",
                dict(key=config["selection_key"], identity=identity, selected=selected))
    digest = cache(digest_file)
    fingerprints = {str(p): source_fingerprint(p, digest=digest) for p in paths}
    pending = pending_episodes(
        paths, output, fingerprints, fingerprint, overwrite=args.overwrite, resume=args.resume
    )
    print(f"[OfflineRender] {len(pending)} pending, {len(paths)-len(pending)} skipped", flush=True)
    rendering_started = time.perf_counter()
    active_processes = min(args.render_envs, getattr(args, "active_render_envs", None) or args.render_envs,
                           len(pending))
    if pending:
        jobs = [dict(
            episodes=[str(p) for p in pending[i::active_processes]],
            output=str(output),
            encode_workers=max(1, args.encode_workers // active_processes),
            fingerprints=fingerprints,
            render_fingerprint=fingerprint,
            render_config=config,
            worker_index=i,
        ) for i in range(active_processes)]
        run_children(jobs, output, "render_job")
    results = [json.loads((output / p.parent.name / "render.json").read_text()) for p in pending]
    elapsed = time.perf_counter() - started
    rendering_s = time.perf_counter() - rendering_started
    count = sum(r["frames"] for r in results)
    stages = [json.loads((output / f"worker_metrics_{i}.json").read_text())
              for i in range(active_processes)]
    pipeline_wall = (
        max(s["pipeline_finished_monotonic"] for s in stages)
        - min(s["pipeline_started_monotonic"] for s in stages)
    ) if stages else 0.0
    atomic_json(output / "batch_metrics.json", dict(
        wall_s=elapsed, rendering_wall_s=rendering_s, frames=count,
        frames_per_second=count / elapsed, rendering_frames_per_second=count / rendering_s,
        pipeline_wall_s=pipeline_wall, pipeline_frames_per_second=count / pipeline_wall if pipeline_wall else 0.0,
        completed=len(results), skipped=len(paths)-len(pending), gpu=gpu,
        selected=selected, active_processes=active_processes, stages=stages,
    ))


def render_episodes(visual, job, pool, scene_path):
    from collections import deque
    from itertools import islice
    from types import SimpleNamespace

    import omni.timeline

    from .render_pipeline import EncoderPool, atomic_json, load_replay_model, prepare_episode

    paths = iter(job["episodes"])
    # Keep the same three-episode lookahead while rendering one camera at a time.
    futures = deque((path, pool.submit(prepare_episode, path)) for path in islice(paths, 3))
    history = []
    encoders = EncoderPool(job["encode_workers"])
    prepare_s = pose_wait_s = frames = 0
    started = time.perf_counter()
    peak = gpu_info()["used_mib"]
    try:
        while futures:
            path, future = futures.popleft()
            begin = time.perf_counter()
            prepared = future.result()
            pose_wait_s += time.perf_counter() - begin
            prepare_s += prepared["prepare_s"]
            following = next(paths, None)
            if following is not None:
                futures.append((following, pool.submit(prepare_episode, following)))
            meta = prepared["meta"]
            directory = Path(path).parent
            episode_scene = (directory / meta["scene"]).resolve()
            if episode_scene != scene_path:
                source, _, _ = scene_assets(episode_scene, no_3dgs=True)
                model = load_replay_model((directory / meta["model"]).resolve())
                visual.scene.set_object(model, source)
                scene_path = episode_scene
            layout = meta["reset"]["layout"]
            visual.set_episode(meta["reset"])
            identifier = meta["episode_index"]
            encoders.send("start", identifier, dict(
                destination=str(Path(job["output"]) / Path(path).parent.name),
                started=time.perf_counter(), expected=meta["transitions"], timestamps=prepared["timestamps"],
                result=dict(episode_index=identifier, layout=layout, capture_history=list(history),
                            randomization=meta["reset"].get("randomization"),
                            source_env_id=meta["env_id"], source_fingerprint=job["fingerprints"][path],
                            render_fingerprint=job["render_fingerprint"], render_config=job["render_config"],
                            prepare_s=prepared["prepare_s"]),
            ))
            for index in range(meta["transitions"]):
                pose = SimpleNamespace(time=index / 50,
                                       **{key: value[index] for key, value in prepared["poses"].items()})
                # Exactly one synchronous capture per saved state; no episode warm-up frames.
                encoders.frame(identifier, index, visual.render(pose))
                frames += 1
                if frames % 250 == 0:
                    peak = max(peak, gpu_info()["used_mib"])
                    encoders.poll()
                    print(f"[OfflineRender] {len(encoders.finished)} complete; {frames} frames; GPU={peak} MiB", flush=True)
            encoders.send("finish", identifier, dict(
                timeline_time=omni.timeline.get_timeline_interface().get_current_time()
            ))
            history.append(identifier)
        encoders.wait(history)
        finished = time.perf_counter()
        atomic_json(Path(job.get("scratch", job["output"])) / f'worker_metrics_{job["worker_index"]}.json', dict(
            wall_s=finished-started, pipeline_started_monotonic=started,
            pipeline_finished_monotonic=finished, frames=frames,
            prepare_s=prepare_s, pose_wait_s=pose_wait_s,
            startup_s=job["startup_s"], scene_load_s=job["scene_load_s"],
            submit_s=visual.submit_s, capture_s=visual.capture_s, readback_s=visual.readback_s,
            encoder_queue_wait_s=encoders.queue_wait_s, peak_gpu_mib=peak,
            encode_s=sum(r["encode_s"] for r in encoders.finished.values()),
            stats_s=sum(r["stats_s"] for r in encoders.finished.values()),
        ))
    finally:
        encoders.close(abort=sys.exc_info()[0] is not None)


def _link_shader_cache(portable, root):
    """Run after dropping privileges; only persist the two Kit shader caches."""
    if not root.is_absolute():
        raise ValueError("GRAIL_RENDER_SHADER_CACHE must be an absolute path")
    cache = portable / "cache"
    cache.mkdir(exist_ok=True)
    root.mkdir(mode=0o700, exist_ok=True)
    if root.is_symlink() or root.stat().st_uid != os.geteuid():
        raise ValueError(f"Expected a worker-owned shader cache directory: {root}")
    for name in ("nv_shadercache", "shadercache"):
        target = root / name
        target.mkdir(mode=0o700, exist_ok=True)
        if target.is_symlink() or target.stat().st_uid != os.geteuid():
            raise ValueError(f"Expected a worker-owned shader cache directory: {target}")
        link = cache / name
        try:
            link.symlink_to(target, target_is_directory=True)
        except FileExistsError:
            # Another worker in the same run can install the link first.
            if not link.is_symlink() or link.readlink() != target:
                raise
    print(f"[OfflineRender] persistent Kit shader cache={root}", flush=True)


def run_jobs(job):
    # Bind before any native imports so Kit, the encoder and replay inherit
    # this worker's mask. SimulationApp sizes its pools from os.cpu_count(),
    # which ignores affinity, and also overrides OPENBLAS_NUM_THREADS.
    if "cpu_ids" in job:
        os.sched_setaffinity(0, job["cpu_ids"])
        threads = min(len(job["cpu_ids"]), int(os.environ.get("GRAIL_ISAAC_CPU_THREADS", "32")))
        os.environ["GRAIL_ISAAC_CPU_THREADS"] = str(threads)
        print(f"[OfflineRender] CPUs={job['cpu_ids']} Isaac threads={threads}", flush=True)
    # Offline workers never hot-reload extensions. Leave inotify capacity for
    # OmniClient's file provider when many Kit processes share the same UID.
    sys.argv[:] = [sys.argv[0], "--/app/extensions/fsWatcherEnabled=false"]
    portable_root = os.environ.get("GRAIL_KIT_PORTABLE_ROOT")
    if portable_root:
        shader_cache = os.environ.get("GRAIL_RENDER_SHADER_CACHE")
        if shader_cache:
            _link_shader_cache(Path(portable_root), Path(shader_cache))
        sys.argv.extend(("--portable-root", portable_root))
    os.environ.setdefault("MUJOCO_GL", "egl")
    from gear_sonic.utils.mujoco_sim.render_worker import create_camera_app

    boot_started = time.perf_counter()
    app = create_camera_app()
    visual = None
    textures = TemporaryDirectory(dir=job.get("scratch", job["output"]))
    try:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp

        from gear_sonic.utils.mujoco_sim.isaac_visual import IsaacVisual

        from .render_pipeline import load_replay_model

        booted = time.perf_counter()
        first = Path(job["episodes"][0])
        meta = json.loads(first.read_text())
        scene_path = (first.parent / meta["scene"]).resolve()
        model_path = (first.parent / meta["model"]).resolve()
        source, _, background = scene_assets(scene_path, no_3dgs=job["render_config"].get("no_3dgs", False))
        model = load_replay_model(model_path)
        visual = IsaacVisual(
            app, model, textures.name, background, source, model_path=model_path,
        )
        job["startup_s"] = booted - boot_started
        job["scene_load_s"] = time.perf_counter() - booted
        with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
            render_episodes(visual, job, pool, scene_path)
    finally:
        failed = sys.exc_info()[0] is not None
        if failed:
            import traceback

            traceback.print_exc()
        if visual is not None:
            visual.close()
        textures.cleanup()
        # Kit's fast shutdown exits the interpreter; report failures before closing it.
        if failed:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        app.close()


if __name__ == "__main__":
    run_jobs(json.loads(Path(sys.argv[1]).read_text()))
