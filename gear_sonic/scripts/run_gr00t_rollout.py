"""Run the Lab100 task with GR00T inference and one Isaac RGB frame per step."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
from functools import partial
from itertools import count, groupby
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
import time
import traceback

from gear_sonic.utils.grail.offline_task import DEFAULT_TASK_TEMPLATE
from gear_sonic.utils.grail.randomization import enabled

ROOT = Path(__file__).resolve().parents[2]
INFERENCE_STEPS = 20
SYNC_INFERENCE_STEPS = 10
CHUNK_STEPS = 40
HOLD_STEPS = 10
PARALLEL_CYCLE_EPISODE_LIMIT = 500
# Indices in the offline simulator's COMMAND_NAMES, in the training export order.
# Kit and Pinocchio load incompatible native dependencies in the same process.
STATE_GROUPS = {
    "left_leg": slice(0, 6),
    "right_leg": slice(6, 12),
    "waist": slice(12, 15),
    "left_arm": slice(15, 22),
    "right_arm": slice(22, 29),
    "left_hand": [32, 33, 34, 35, 29, 30, 31],
    "right_hand": [39, 40, 41, 42, 36, 37, 38],
}


def policy_connection(context, port):
    import zmq

    socket = context.socket(zmq.REQ)
    socket.linger = 0
    socket.rcvtimeo = socket.sndtimeo = 15_000
    socket.connect(f"tcp://127.0.0.1:{port}")
    return socket


def preview_publisher(context, port):
    import zmq

    socket = context.socket(zmq.PUB)
    socket.linger = 0
    socket.sndhwm = 8
    socket.bind(f"tcp://0.0.0.0:{port}")
    return socket


def request_action(socket, episode_id, step, rgb, state, prompt, min_latency=0.):
    import msgpack
    import numpy as np
    import zmq

    started = time.monotonic()
    request = dict(
        endpoint="get_action_rgb",
        data=dict(episode_id=episode_id, step=step, rgb=rgb.tobytes(), state=state, prompt=prompt),
    )
    try:
        socket.send(msgpack.packb(request, use_bin_type=True))
        reply = msgpack.unpackb(socket.recv(), raw=False)
    except zmq.Again as exc:
        raise TimeoutError(f"GR00T timed out for episode {episode_id}, observation step {step}") from exc
    if "error" in reply:
        raise RuntimeError(reply["error"])
    if (reply["episode_id"], reply["step"]) != (episode_id, step):
        raise ValueError("GR00T reply does not match its observation")
    actions = np.frombuffer(reply["actions"], dtype="<f4").reshape(CHUNK_STEPS, 78).copy()
    if not np.isfinite(actions).all():
        raise ValueError("GR00T returned nonfinite actions")
    tokens = actions[:, :64]
    tokens[:] = np.clip(np.rint(tokens * 16), -16, 15) / 16
    # Only the inference worker waits. Include the actual RPC time in the sampled latency.
    remaining = min_latency - (time.monotonic() - started)
    if remaining > 0:
        time.sleep(remaining)
    return episode_id, step, actions, time.monotonic() - started


def submit_observation(worker, socket, env, rgb, *, min_latency=0.):
    from gear_sonic.utils.data_collection.transforms import compute_projected_gravity

    joints = env.data.qpos[env.qadr]
    gravity = compute_projected_gravity(env.data.qpos[3:7])
    if env.gr00t_noise is not None:
        noise = env.gr00t_noise[env.step_index]
        joints += noise[:43]
        gravity += noise[43:]
    state = {key: joints[indices] for key, indices in STATE_GROUPS.items()}
    state["projected_gravity"] = gravity
    state_bytes = {key: values.astype("<f4", copy=False).tobytes() for key, values in state.items()}
    return worker.submit(
        request_action, socket, env.episode, env.step_index, rgb, state_bytes, env.task_description, min_latency,
    )


def run_episode(env, visual, decoder, infer, encode, pending, *, synchronous=False, check_stop=None):
    import numpy as np

    from gear_sonic.utils.grail.randomization import observation_noise

    env.gr00t_noise = observation_noise(env.params, env.steps)
    env.record_integration_state()
    env.trace["decoder_action"] = np.empty((env.steps, 29), dtype=np.float32)
    env.trace["observation_step"] = np.empty(env.steps, dtype=np.int32)
    env.trace["chunk_index"] = np.empty(env.steps, dtype=np.int32)
    env.trace["held_action"] = np.empty(env.steps, dtype=bool)
    for key in ("q", "dq", "kp", "kd", "tau"):
        env.trace[f"command_{key}"] = np.empty((env.steps, 43), dtype=np.float32)
    chunk, source_step = None, 0
    request_interval = SYNC_INFERENCE_STEPS if synchronous else INFERENCE_STEPS
    # Expire the sync chunk at the request boundary so physics waits for the next reply.
    usable_steps = request_interval if synchronous else CHUNK_STEPS + HOLD_STEPS
    last_request = -request_interval
    latency = None
    if not synchronous and env.params:
        latency = np.random.default_rng([env.seed, 4])
        env.trace["inference_delay_s"] = np.zeros(env.steps, dtype=np.float32)
    encoded = None
    for step in range(env.steps):
        if check_stop is not None:
            check_stop()
        started = time.monotonic()
        rgb = visual.render(env.data)
        while True:
            if pending is not None and pending.done():
                episode_id, observed, actions, elapsed = pending.result()
                pending = None
                if episode_id == env.episode and 0 <= step - observed < CHUNK_STEPS:
                    chunk, source_step = actions, observed
                    print(f"[GR00T] {episode_id}:{observed} -> step {step} in {elapsed:.3f}s", flush=True)
                else:
                    print(f"[GR00T] Discarded action chunk {episode_id}:{observed}", flush=True)

            offset = step - source_step
            has_action = chunk is not None and offset < usable_steps
            if pending is None and (not has_action or step - last_request >= request_interval):
                if latency is None:
                    pending = infer(env, rgb)
                else:
                    delay = latency.uniform(.025, .080)
                    env.trace["inference_delay_s"][step] = delay
                    pending = infer(env, rgb, min_latency=delay)
                last_request = step
            if has_action:
                break
            # The current image is already available while physics waits for a valid chunk.
            pending.result()

        index = min(offset, CHUNK_STEPS - 1)
        action = chunk[index]
        if encoded is not None:
            encoded.result()
        reply, = decoder([dict(env.decoder_request(), action=action.tolist())])
        env.step(reply, action)
        env.trace["observation_step"][step] = source_step
        env.trace["chunk_index"][step] = index
        env.trace["held_action"][step] = offset >= CHUNK_STEPS
        encoded = encode(step, rgb)
        if not synchronous:
            time.sleep(max(0, 0.02 - (time.monotonic() - started)))

    encoded.result()
    return pending


def prepare_run(args):
    from gear_sonic.utils.grail.assets import collection_objects, prepared_object_keys
    from gear_sonic.utils.grail.render_pipeline import atomic_json

    if args.cycle_objects and not args.object_key:
        keys = prepared_object_keys(args.dataset_dir, args.cache_dir)
    else:
        keys = collection_objects(args.dataset_dir, args.object_key, args.cache_dir)
    if args.cycle_objects and len(keys) < 2:
        raise ValueError(f"--cycle-objects requires at least two distinct prepared objects in {args.dataset_dir}")
    check_object_count(args, keys)
    if args.all_objects:
        from gear_sonic.utils.grail.rollout_manifest import checkpoint_identity

        confirm_policy_server(args, checkpoint_identity(args.checkpoint))
        print(f"[GR00T] {len(keys)} objects × {args.episodes_per_object} episodes = "
              f"{len(keys) * args.episodes_per_object}", flush=True)

    traces = args.output / "traces"
    traces.mkdir(parents=True)
    atomic_json(traces / "scene.json", dict(task=args.task, policy="gr00t", objects=keys))
    return keys


def check_object_count(args, keys):
    if args.expected_objects is not None and len(keys) != args.expected_objects:
        raise ValueError(f"Expected {args.expected_objects} objects in {args.dataset_dir}, found {len(keys)}")


def assigned_object_runs(args, keys, worker_index):
    if args.cycle_objects and args.num_envs == 1:
        episodes = count(worker_index, args.num_envs)
    else:
        episode_count = (
            PARALLEL_CYCLE_EPISODE_LIMIT if args.cycle_objects else len(keys) * args.episodes_per_object
        )
        episodes = range(worker_index, episode_count, args.num_envs)
    for object_index, run in groupby(episodes, key=lambda episode: episode // args.episodes_per_object):
        yield keys[object_index % len(keys)], run


def episode_runs(args, keys, worker_index):
    if args.episode_manifest is None:
        for key, episodes in assigned_object_runs(args, keys, worker_index):
            yield key, ((ep, args.seed + ep, None) for ep in episodes)
    else:
        cases = (ep for ep in args.pending_cases if ep["episode_index"] % args.num_envs == worker_index)
        for key, episodes in groupby(cases, key=lambda ep: ep["object_key"]):
            yield key, ((ep["episode_index"], ep["seed"], ep) for ep in episodes)


def collect(args, app, keys, check_stop):
    import zmq

    from gear_sonic.utils.grail.gr00t_video import EpisodeVideo
    from gear_sonic.utils.grail.offline_collect import Decoder, prepare_scene
    from gear_sonic.utils.grail.offline_render import scene_assets
    from gear_sonic.utils.grail.offline_sim import OfflineEnvironment, load_environment_scene
    from gear_sonic.utils.grail.rollout_manifest import check_placement
    from gear_sonic.utils.mujoco_sim.isaac_visual import IsaacVisual

    traces, renders = args.output / "traces", args.output / "renders"
    worker_index = args.worker_index or 0
    work_dir, objects_dir = args.output, traces / "objects"
    if args.worker_index is not None:
        work_dir = args.output / "workers" / str(worker_index)
        work_dir.mkdir(parents=True, exist_ok=args.episode_manifest is not None)
        if args.episode_manifest is None:
            objects_dir = work_dir / "objects"
    synchronous = args.inference_mode == "sync"
    with ExitStack() as stack:
        transport = stack.enter_context(zmq.Context())
        inference = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        encoder = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        client = inference.submit(policy_connection, transport, args.port).result()
        stack.callback(lambda: inference.submit(client.close).result())
        preview = None
        if not synchronous:
            preview = encoder.submit(preview_publisher, transport, args.preview_port).result()
            stack.callback(lambda: encoder.submit(preview.close).result())
        decoder = Decoder(args.decoder_executable, args.decoder_model, work_dir / "decoder.log")
        stack.callback(decoder.close)
        infer = partial(submit_observation, inference, client)
        if preview is not None:
            print(f"[GR00T] H.264 preview listening on {args.preview_port}", flush=True)

        visual, pending = None, None
        prepared = set(keys) if args.episode_manifest is not None else set()
        for key, episodes in episode_runs(args, keys, worker_index):
            check_stop()
            scene_dir = objects_dir / key
            if key not in prepared:
                prepare_scene(args, scene_dir, key)
                prepared.add(key)
            model, scene, initial = load_environment_scene(scene_dir)
            env = OfflineEnvironment(
                model, scene, initial, worker_index, traces, args.steps, scene_dir,
                release_by_distance=False,
            )
            source, _, background = scene_assets(scene_dir / "scene.json", no_3dgs=args.no_3dgs)
            if visual is None:
                visual = IsaacVisual(
                    app, model, work_dir, background, source, model_path=scene_dir / "model.mjb",
                )
                stack.callback(visual.close)
                if args.worker_index is not None:
                    (work_dir / "ready").touch()
                    print(f"[GR00T] Worker {worker_index} ready", flush=True)
                    while not (work_dir.parent / "start").exists():
                        check_stop()
                        time.sleep(0.1)
            else:
                visual.scene.set_object(model, source)

            for episode, seed, case in episodes:
                check_stop()
                env.start_episode(episode, seed)
                visual.set_episode(env.reset_details)
                if case is not None:
                    if env.task_description != case["task"]:
                        raise ValueError(f"Episode {episode} task differs from the frozen placement")
                    check_placement(case, env.reset_details, env.data.qpos[:7])
                print(f"[GR00T] Episode {episode} · {key} · {env.task_description}", flush=True)
                video = encoder.submit(
                    EpisodeVideo, renders / f"episode_{episode:06d}", f"{args.output.name}:{episode}", preview,
                ).result()
                started = time.monotonic()
                try:
                    encode = partial(encoder.submit, video.write)
                    pending = run_episode(
                        env, visual, decoder, infer, encode, pending,
                        synchronous=synchronous, check_stop=check_stop,
                    )
                    encoder.submit(video.finish, env.trace["sim_time"][:-1], env.reset_details).result()
                finally:
                    encoder.submit(video.close).result()
                path = env.save()
                rate = args.steps / (time.monotonic() - started)
                print(f"[GR00T] Saved {path} at {rate:.1f} control steps per wall second", flush=True)
        decoder([])


def run_workers(command, worker_indices, output, *, lock_fd=None):
    worker_indices = tuple(worker_indices)
    workers = []
    stopping = False
    failed = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    with ExitStack() as signals:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous = signal.signal(signum, stop)
            signals.callback(signal.signal, signum, previous)
        try:
            workers_dir = output / "workers"
            for position, index in enumerate(worker_indices, 1):
                if stopping:
                    break
                print(f"[GR00T] Warming up worker {position}/{len(worker_indices)} (slot {index})", flush=True)
                workers.append(subprocess.Popen(
                    [*command, "--worker-index", str(index)], start_new_session=True,
                    pass_fds=(lock_fd,) if lock_fd is not None else (),
                ))
                ready = workers_dir / str(index) / "ready"
                deadline = time.monotonic() + 360
                while not stopping and not ready.exists():
                    if any(worker.poll() is not None for worker in workers):
                        raise RuntimeError(f"GR00T worker exited before all cameras were ready ({index=})")
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"GR00T worker {index} camera startup timed out")
                    time.sleep(0.1)
            if not stopping:
                (workers_dir / "start").touch()
            while not stopping:
                statuses = [worker.poll() for worker in workers]
                if None not in statuses or any(status not in (None, 0) for status in statuses):
                    break
                time.sleep(0.1)
        finally:
            terminating = [worker for worker in workers if worker.poll() is None]
            for worker in terminating:
                worker.terminate()
            deadline = time.monotonic() + 30
            for index, worker in zip(worker_indices, workers):
                try:
                    status = worker.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    print(f"[GR00T] Worker {index} did not stop within 30s", file=sys.stderr, flush=True)
                    terminate_worker_group(worker)
                    worker.wait()
                    failed = True
                    continue
                if status:
                    terminate_worker_group(worker)
                    if status != -signal.SIGTERM or worker not in terminating:
                        print(f"[GR00T] Worker {index} exited with status {status}", file=sys.stderr, flush=True)
                        failed = True
    return int(failed)


def terminate_worker_group(worker):
    try:
        os.killpg(worker.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_simulation(args, keys):
    from gear_sonic.utils.grail.offline_render import kit_environment
    from gear_sonic.utils.mujoco_sim.render_worker import create_camera_app

    os.environ.update(kit_environment())
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.argv[:] = sys.argv[:1]  # Kit also reads argv.

    stopping = False

    def interrupt(*_):
        nonlocal stopping
        stopping = True

    def check_stop():
        if stopping:
            raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    app = None
    try:
        app = create_camera_app()
        signal.signal(signal.SIGTERM, interrupt)
        check_stop()
        collect(args, app, keys, check_stop)
    except KeyboardInterrupt:
        print("[GR00T] Stopped. Completed episodes are ready to export.", flush=True)
    except Exception:
        # Kit's exit hook can discard Python's exit status on a failed run.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    if app is not None:
        app.close(wait_for_replicator=False)


def confirm_policy_server(args, expected):
    import msgpack
    import zmq

    with zmq.Context() as context, policy_connection(context, args.port) as socket:
        socket.send(msgpack.packb({"endpoint": "get_checkpoint_identity"}, use_bin_type=True))
        try:
            reply = msgpack.unpackb(socket.recv(), raw=False)
        except zmq.Again as error:
            raise TimeoutError(f"GR00T policy server is not ready on port {args.port}") from error
        if reply.get("checkpoint") != expected:
            raise ValueError(f"Policy server on port {args.port} does not serve {expected['path']}")


def prepare_pending_cases(args, pending, lock_fd):
    from gear_sonic.utils.grail.offline_collect import prepare_scene
    from gear_sonic.utils.grail.render_pipeline import atomic_json
    from gear_sonic.utils.grail.rollout_manifest import episode_artifacts

    output = args.output
    objects = output / "traces" / "objects"
    objects.mkdir(exist_ok=True)
    for key in dict.fromkeys(ep["object_key"] for ep in pending):
        scene = objects / key
        if not scene.exists():
            # Build at the same directory depth so the scene's relative asset paths stay valid.
            with TemporaryDirectory(dir=objects) as temporary:
                staging = Path(temporary)
                prepare_scene(args, staging, key)
                staging.rename(scene)

    for ep in pending:
        artifacts = [path for path in episode_artifacts(output, ep["episode_index"])
                     if path.exists() or path.is_symlink()]
        if artifacts:
            archive = output / "incomplete"
            archive.mkdir(exist_ok=True)
            directory = Path(mkdtemp(prefix=f"episode_{ep['episode_index']:06d}-", dir=archive))
            for path in artifacts:
                path.rename(directory / path.parent.name)

    indices = sorted({ep["episode_index"] % args.num_envs for ep in pending})
    (output / "workers" / "start").unlink(missing_ok=True)
    for index in indices:
        (output / "workers" / str(index) / "ready").unlink(missing_ok=True)
    atomic_json(output / "pending_cases.json", pending)
    command = [sys.executable, "-u", "-m", "gear_sonic.scripts.run_gr00t_rollout", *sys.argv[1:]]
    return run_workers(command, indices, output, lock_fd=lock_fd)


def run_manifest(args):
    from gear_sonic.utils.grail.assets import collection_objects
    from gear_sonic.utils.grail.offline_render import digest_file
    from gear_sonic.utils.grail.render_pipeline import atomic_json
    from gear_sonic.utils.grail.rollout_manifest import (
        checkpoint_identity, json_digest, load_manifest, pending_episodes, read_json, scene_identity,
    )

    manifest = load_manifest(args.episode_manifest)
    if manifest["scene_inputs"] != scene_identity(args):
        raise ValueError("Lab100 assets, initial pose, scene config or robot model differ from the manifest")
    episodes = manifest["episodes"]
    checkpoint = checkpoint_identity(args.checkpoint)
    identity = dict(manifest_sha256=json_digest(manifest), checkpoint=checkpoint, randomize=enabled(),
                    decoder_sha256=digest_file(args.decoder_model), steps=args.steps, task=args.task)
    if args.no_3dgs:
        identity.update(no_3dgs=True)
    keys = collection_objects(args.dataset_dir, (ep["object_key"] for ep in episodes), args.cache_dir)
    check_object_count(args, keys)
    if not args.resume:
        args.output.mkdir(parents=True)
    if not args.output.is_dir():
        raise FileNotFoundError(f"Missing evaluation run: {args.output}")

    with (args.output / ".rollout.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Evaluation run already active: {args.output}") from error
        record = args.output / "evaluation_run.json"
        if args.resume:
            if read_json(record) != identity:
                raise ValueError("Cannot resume with a different manifest, checkpoint or rollout configuration")
        else:
            atomic_json(record, identity)
        traces = args.output / "traces"
        traces.mkdir(exist_ok=True)
        atomic_json(traces / "scene.json", dict(task=args.task, policy="gr00t", objects=keys))
        pending = pending_episodes(args.output, episodes, args.checkpoint, args.steps)
        print(f"[GR00T] {len(episodes) - len(pending)} complete, {len(pending)} pending", flush=True)
        if not pending:
            return 0
        confirm_policy_server(args, checkpoint)
        status = prepare_pending_cases(args, pending, lock.fileno())
        remaining = pending_episodes(args.output, episodes, args.checkpoint, args.steps)
        if remaining:
            print(f"[GR00T] Evaluation incomplete ({len(remaining)} pending); resume this run",
                  file=sys.stderr, flush=True)
        return status or int(bool(remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model-dir", type=Path, required=True, help="Checkpoint used by the running policy server",
    )
    parser.add_argument("--object-asset-dir", "--dataset-dir", dest="dataset_dir", type=Path,
                        default=ROOT / "gear_sonic/data/grail/100obj",
                        help="GRAIL asset directory containing object_usd/ and bps/ (default: 100obj)")
    parser.add_argument("--expected-objects", type=int, help="Fail if the selected object count differs")
    parser.add_argument("--episode-manifest", type=Path, help="Frozen cases for synchronous evaluation")
    parser.add_argument("--resume", action="store_true", help="Continue a run using the same evaluation manifest")
    parser.add_argument("--object-key", action="append", help="Select one or more object keys")
    objects = parser.add_mutually_exclusive_group()
    objects.add_argument("--all-objects", action="store_true",
                         help="Run the specified quota for every USD object, then exit")
    objects.add_argument(
        "--cycle-objects", action="store_true",
        help=(
            "Cycle through prepared objects. Four parallel envs stop after "
            f"{PARALLEL_CYCLE_EPISODE_LIMIT} total episodes."
        ),
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--initial-pose", type=Path, default=ROOT / "gear_sonic/config/grail/carry_initial_pose.json",
    )
    parser.add_argument("--scene-config", type=Path, default=ROOT / "gear_sonic/config/grail/apple_2.yaml")
    parser.add_argument("--no-3dgs", action="store_true",
                        help="Lab100 always renders the full USD layout without 3DGS")
    parser.add_argument(
        "--robot-scene", type=Path, default=ROOT / "gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml",
    )
    parser.add_argument(
        "--decoder-model", type=Path,
        default=ROOT / "gear_sonic_deploy/policy/grail_model/model_decoder_grail.onnx",
    )
    parser.add_argument(
        "--decoder-executable", type=Path, default=ROOT / "gear_sonic_deploy/target/release/grail_offline_decoder",
    )
    parser.add_argument("--episodes-per-object", type=int, default=1,
                        help="Number of episodes per selected object in a finite run (default: 1)")
    parser.add_argument("--duration", type=float, default=25.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task", default=DEFAULT_TASK_TEMPLATE)
    parser.add_argument("--port", type=int, default=5550)
    parser.add_argument("--preview-port", type=int, default=5555)
    parser.add_argument(
        "--inference-mode", choices=("async", "sync"), default="async",
        help="Sync waits for a new chunk every 10 control steps and records locally without live preview",
    )
    parser.add_argument(
        "--num-envs", type=int, default=1,
        help="Parallel rollout processes (1 or 4 without a manifest; parallel runs require sync)",
    )
    parser.add_argument("--worker-index", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.steps = round(args.duration * 50)
    if args.steps < 1 or abs(args.steps / 50 - args.duration) > 1e-9:
        parser.error("--duration must be a positive multiple of 0.02 seconds")
    if args.episodes_per_object < 1:
        parser.error("--episodes-per-object must be positive")
    if args.expected_objects is not None and args.expected_objects < 1:
        parser.error("--expected-objects must be positive")
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.episode_manifest is None and args.num_envs not in (1, 4):
        parser.error("--num-envs must be 1 or 4 without an episode manifest")
    if args.num_envs > 1 and args.inference_mode != "sync":
        parser.error("parallel rollout requires --inference-mode sync")
    if args.worker_index is not None and not 0 <= args.worker_index < args.num_envs:
        parser.error("--worker-index must be between 0 and --num-envs minus 1")
    if args.worker_index is not None and args.num_envs != 4 and args.episode_manifest is None:
        parser.error("--worker-index without a manifest requires --num-envs 4")
    if args.inference_mode == "async" and args.port == args.preview_port:
        parser.error("policy and preview ports must be distinct in async mode")
    if args.cycle_objects and args.episodes_per_object != 1:
        parser.error("--cycle-objects requires one episode per object per pass")
    if args.all_objects and args.object_key:
        parser.error("--all-objects cannot be combined with --object-key")
    if args.episode_manifest is not None:
        if (args.inference_mode != "sync" or args.cycle_objects or args.all_objects or args.object_key
                or args.episodes_per_object != 1):
            parser.error("--episode-manifest requires sync and supplies its own object selection and quotas")
    elif args.resume:
        parser.error("--resume requires --episode-manifest")
    elif not (args.cycle_objects or args.all_objects or args.object_key):
        args.object_key = ["pickup_table__alcohol_10__001"]
    args.output = args.output.resolve()
    args.dataset_dir = args.dataset_dir.resolve()
    args.checkpoint = args.model_dir.resolve()
    args.no_release_override = True

    if args.episode_manifest is not None:
        if args.worker_index is None:
            return run_manifest(args)
        args.pending_cases = json.loads((args.output / "pending_cases.json").read_text())
        scene = json.loads((args.output / "traces" / "scene.json").read_text())
        run_simulation(args, scene["objects"])
        return 0
    if args.num_envs == 1:
        run_simulation(args, prepare_run(args))
        return 0
    if args.worker_index is None:
        keys = prepare_run(args)
        num_workers = args.num_envs
        if not args.cycle_objects:
            num_workers = min(num_workers, len(keys) * args.episodes_per_object)
        command = [sys.executable, "-u", "-m", "gear_sonic.scripts.run_gr00t_rollout", *sys.argv[1:]]
        return run_workers(command, range(num_workers), args.output)
    scene = json.loads((args.output / "traces" / "scene.json").read_text())
    run_simulation(args, scene["objects"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
