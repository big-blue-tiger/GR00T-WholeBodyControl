"""Simulation-side task, episode, actor IPC and existing C++ v4 bridge."""

from concurrent.futures import ThreadPoolExecutor
import json
import time
import uuid

import msgpack
import mujoco
import numpy as np
import zmq

from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message

from .episode import load_initial_pose, reset_scene
from .observations import Observations
from .offline_data import SUCCESS_DISTANCE_M, object_position_columns
from .offline_task import OFFLINE_TASKS, describe_task, release_position_world
from .plan import CarryPlannerConfig
from .task import CarryTask
from .transport import pack, socket, unpack

EPISODE_DURATION = 25.0
RECOVERY_DURATION = 5.0


class GrailRuntime:
    def __init__(self, env):
        self.env, self.model, self.data = env, env.mj_model, env.mj_data
        self.cfg, self.manifest = env.grail_scene, env.grail_manifest
        self.seed = env.config["GRAIL_SEED"]
        self.rng = np.random.default_rng(self.seed)
        self.episodes_per_object = env.episodes_per_object
        self.total_episodes = (
            len(env.object_keys) * self.episodes_per_object if self.episodes_per_object is not None else None
        )
        self.completed_episodes = 0
        self.task_name = env.config.get("GRAIL_TASK_NAME")
        self.task_profile = OFFLINE_TASKS[self.task_name] if self.task_name is not None else None
        self.duration = EPISODE_DURATION
        self.planner = CarryPlannerConfig(**self.cfg["planner"])
        self.observations = Observations(self.model, self.cfg, self.manifest["bps"])
        self.initial = load_initial_pose(env.config["GRAIL_INITIAL_POSE"])
        self.recovery = self.recovery_future = self.scene_future = None
        self.scene_data_future = None
        if env.config.get("GRAIL_RECOVERY"):
            from .checkpoints import DEFAULT_CHECKPOINT
            from .recovery import RecoveryInitializer

            self.recovery_checkpoint = env.config.get("GRAIL_RECOVERY_CHECKPOINT") or DEFAULT_CHECKPOINT
            self.recovery = RecoveryInitializer(self.model, self.cfg, self.recovery_checkpoint)
            self.duration = RECOVERY_DURATION
        self.reset_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="grail-reset")
            if self.recovery is not None or env.grail_object_cycle else None
        )
        self.reward_value = None
        if checkpoint := env.config.get("GRAIL_REWARD_VALUE_CHECKPOINT"):
            from .carry_reward_value import CarryRewardValueMonitor

            self.reward_value = CarryRewardValueMonitor(
                checkpoint, env, self.observations, self.duration
            )
        self.context = zmq.Context()
        self.states = socket(
            self.context, zmq.PUB, env.config["GRAIL_OBSERVATION_ENDPOINT"], bind=True
        )
        self.actions = socket(self.context, zmq.SUB, env.config["GRAIL_ACTION_ENDPOINT"])
        self.decoder = socket(self.context, zmq.PUB, "tcp://127.0.0.1:5556", bind=True)
        self.debug = socket(self.context, zmq.SUB, "tcp://127.0.0.1:5557", topic=b"g1_debug")
        self.log = (
            open(env.config["GRAIL_LOG"], "a", buffering=1) if env.config.get("GRAIL_LOG") else None
        )
        self.session = uuid.uuid4().hex
        self.episode = 0
        self.sequence = 0
        self.last_report = time.monotonic()
        if self.total_episodes is not None:
            print(
                f"[GRAIL] {len(env.object_keys)} objects × {self.episodes_per_object} episodes = "
                f"{self.total_episodes}", flush=True,
            )
        self.reset()

    def event(self, kind, **details):
        entry = dict(
            event=kind, episode_id=self.episode_id, sim_time=float(self.data.time),
            object_key=self.manifest["object_key"], **details,
        )
        if self.log:
            self.log.write(json.dumps(entry) + "\n")
        print("[GRAIL] " + json.dumps(entry), flush=True)

    def reset(self, *, finished=False):
        if self.episode and self.env.grail_object_cycle and (
            self.episodes_per_object is None
            or (finished and self.completed_episodes % self.episodes_per_object == 0)
        ):
            self.phase = "switching_object"
            return
        self.start_episode()

    def start_episode(self):
        self.episode += 1
        self.episode_id = f"{self.session}:{self.episode}"
        scene_rng = self.rng
        self.episode_metadata = {}
        # Keep the recovery scene fixed so changes between runs come from the
        # sampled grasp pose. A finite carry run uses the offline seed schedule.
        if self.recovery is not None or self.total_episodes is not None:
            seed = self.seed if self.recovery is not None else self.seed + self.completed_episodes
            scene_rng = np.random.default_rng(seed)
            self.episode_metadata["seed"] = seed
        release_position = None
        if self.task_profile is not None:
            release_position = release_position_world(self.cfg, self.task_profile.release_position_scene)
        self.plan, details = reset_scene(
            self.model, self.data, self.cfg, self.manifest, self.initial, scene_rng, self.planner,
            release_position=release_position,
        )
        if self.task_profile is not None:
            self.episode_metadata.update(
                task_name=self.task_name,
                task=describe_task(self.task_profile.prompt, self.manifest["object_key"], self.plan.sparse[0, 1]),
            )
        self.object_position_columns = object_position_columns(self.model)
        self.min_target_distance = float("inf")
        self.update_target_distance()
        self.task = CarryTask(self.plan, self.planner.pickup_settle_s)
        self.observations.reset()
        if self.reward_value is not None:
            self.reward_value.reset()
        self.phase = "flushing"
        self.reset_at = time.monotonic()
        self.next_tick = 0.0
        self.last_wait_tick = 0.0
        self.debug_count = 0
        self.last_debug_index = None
        self.last_action_sequence = -1
        self.pending = None
        self.active = None
        self.sent = {}
        self.arm_at = None
        self.step_count = 0
        self.reported_events = set()
        if self.recovery is None:
            self.event("reset", **self.episode_metadata, **details)
            return
        if self.recovery_future is not None:
            self.recovery_future.cancel()
        self.phase = "preparing"
        # Keep publishing LowState while IK runs. A slow reset on the
        # simulation thread would make the decoder stop receiving feedback.
        self.recovery_future = self.reset_executor.submit(
            self.prepare_recovery, self.data.qpos.copy(),
            self.data.mocap_pos.copy(), self.data.mocap_quat.copy(), details,
        )

    def update_target_distance(self):
        delta = self.data.qpos[self.object_position_columns] - self.plan.final_position
        self.min_target_distance = min(self.min_target_distance, float(np.linalg.norm(delta)))

    def finish_episode(self, *, timeout):
        if self.reward_value is not None:
            self.reward_value.finish_episode(self.episode, self.step_count + 1, timeout=timeout)
        self.update_target_distance()
        self.completed_episodes += 1
        self.event(
            "episode_end", **self.episode_metadata, task_events=self.task.events,
            termination="timeout" if timeout else "fall",
            completed_episodes=self.completed_episodes,
            min_target_distance_m=self.min_target_distance,
            label="success" if self.min_target_distance < SUCCESS_DISTANCE_M else "failure",
        )
        if self.completed_episodes == self.total_episodes:
            self.phase = "complete"
            self.event("collection_end", completed_episodes=self.completed_episodes,
                       episodes_per_object=self.episodes_per_object)
        else:
            self.reset(finished=True)

    def prepare_recovery(self, qpos, mocap_pos, mocap_quat, reset_details):
        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = qpos
        scratch.mocap_pos[:] = mocap_pos
        scratch.mocap_quat[:] = mocap_quat
        mujoco.mj_forward(self.model, scratch)
        recovery_details = self.recovery.apply(scratch, self.rng)
        return scratch.qpos.copy(), dict(reset_details, recovery=recovery_details)

    def send_decoder(self, token, left, right):
        self.decoder.send(
            pack_pose_message(
                dict(
                    token_state=np.asarray(token, dtype=np.float32).reshape(1, 64),
                    left_hand_joints=np.asarray(left, dtype=np.float32).reshape(1, 7),
                    right_hand_joints=np.asarray(right, dtype=np.float32).reshape(1, 7),
                    frame_index=np.array([self.sequence], dtype=np.int64),
                ),
                version=4,
            ),
            zmq.NOBLOCK,
        )

    def initial_hands(self):
        return [
            self.data.qpos[getattr(self.env, side + "_hand_qpos_adr")].copy()
            for side in ("left", "right")
        ]

    def poll_action(self):
        try:
            result = unpack(self.actions.recv(zmq.NOBLOCK))
        except zmq.Again:
            return
        now = time.monotonic()
        if (
            result["episode_id"] != self.episode_id
            or result["sequence"] <= self.last_action_sequence
            or result["sequence"] not in self.sent
            or now - self.sent[result["sequence"]] > 0.15
        ):
            return
        if self.pending is not None and result["sequence"] <= self.pending["sequence"]:
            return
        for name, size in (("action", 66), ("token", 64), ("left", 7), ("right", 7)):
            if result[name].shape != (size,):
                raise ValueError(f"Invalid actor {name} shape")
        if (
            np.max(np.abs(result["token"] * 16 - np.round(result["token"] * 16))) > 1e-6
            or np.any(result["token"] < -1)
            or np.any(result["token"] > 15 / 16)
        ):
            raise ValueError("Actor did not send FSQ codes")
        self.pending = result

    def poll_debug(self, expected):
        try:
            raw = self.debug.recv(zmq.NOBLOCK)
        except zmq.Again:
            return
        packet = msgpack.unpackb(raw[len(b"g1_debug") :], raw=False)
        index = packet["index"]
        token = np.asarray(packet["token_state"])
        # Feedback proves the current static scene reached C++ and it consumed
        # the replacement token. Observe ten consecutive policy log samples.
        matching = token.shape == (64,) and np.allclose(token, expected, atol=1e-6)
        matching &= np.allclose(packet["body_q"], self.data.qpos[self.env.body_qpos_adr], atol=2e-3)
        quat = np.asarray(packet["base_quat"])
        matching &= abs(float(quat @ self.data.qpos[3:7])) > 1 - 1e-5
        matching &= np.allclose(packet["body_dq"], 0, atol=2e-3)
        matching &= np.allclose(packet["base_ang_vel"], 0, atol=2e-3)
        for side in ("left", "right"):
            expected_hand = self.data.qpos[getattr(self.env, side + "_hand_qpos_adr")]
            matching &= np.allclose(packet[side + "_hand_q"], expected_hand, atol=2e-3)
        contiguous = self.last_debug_index is None or index == self.last_debug_index + 1
        self.debug_count = (
            self.debug_count + 1 if matching and contiguous else (1 if matching else 0)
        )
        self.last_debug_index = index

    def publish_observation(self):
        self.sequence += 1
        now = time.monotonic()
        self.sent[self.sequence] = now
        self.sent = {key: value for key, value in self.sent.items() if now - value < 0.2}
        self.states.send(
            pack(
                dict(
                    episode_id=self.episode_id,
                    sequence=self.sequence,
                    sim_time=float(self.data.time),
                    observation_time=now,
                    phase=self.phase,
                    release_requested=bool(self.task.release_requested),
                ),
                proprio=self.observations.proprio(self.data),
                task=self.observations.privileged(self.data, self.task),
            ),
            zmq.NOBLOCK,
        )

    def before_step(self):
        if self.phase == "complete":
            return False
        if self.env.grail_object_cycle and self.scene_future is None:
            self.scene_future = self.reset_executor.submit(self.env.prepare_next_scene)
        if self.phase == "switching_object":
            if not self.scene_future.done():
                return False
            scene = self.scene_future.result()
            if scene is None and self.total_episodes is not None:
                raise RuntimeError("GRAIL collection has no next prepared object before its quota is complete")
            if scene is not None:
                if self.scene_data_future is None:
                    # Native viewer loading waits for the graphics thread. Keep
                    # publishing the old, frozen scene's LowState in the meantime.
                    self.scene_data_future = self.reset_executor.submit(self.env.prepare_scene_data, scene[0])
                if not self.scene_data_future.done():
                    return False
                self.env.replace_scene(*scene, self.scene_data_future.result())
                self.scene_data_future = None
                self.model, self.data = self.env.mj_model, self.env.mj_data
                self.cfg, self.manifest = self.env.grail_scene, self.env.grail_manifest
                self.observations = Observations(self.model, self.cfg, self.manifest["bps"])
                if self.reward_value is not None:
                    self.reward_value.bind_scene(self.observations)
                if self.recovery is not None:
                    self.recovery = type(self.recovery)(
                        self.model, self.cfg, self.recovery_checkpoint
                    )
            self.scene_future = None
            self.start_episode()
            return False
        if self.phase == "preparing":
            if self.recovery_future.done():
                qpos, details = self.recovery_future.result()
                self.recovery_future = None
                self.data.qpos[:] = qpos
                mujoco.mj_forward(self.model, self.data)
                self.phase = "flushing"
                self.reset_at = time.monotonic()
                self.event("reset", episode_duration_s=self.duration, **self.episode_metadata, **details)
            return False
        now = time.monotonic()
        self.poll_action()
        if self.phase != "running":
            # Read the 50 Hz C++ feedback at the 200 Hz physics cadence so
            # wall-clock jitter cannot make a ten-sample barrier impossible.
            if self.phase == "flushing":
                self.poll_debug(np.zeros(64))
            elif self.phase == "arming":
                self.poll_debug(self.active["token"])
            if now - self.last_wait_tick < 0.02:
                return False
            self.last_wait_tick = now
            if self.phase == "flushing":
                left, right = self.initial_hands()
                self.send_decoder(np.zeros(64), left, right)
                if (
                    now - self.reset_at >= 1
                    and self.debug_count >= 10
                    and self.env.unitree_bridge.command_received_at > self.reset_at
                ):
                    self.phase = "first_action"
                    self.observations.reset()
                    self.pending = None
                    self.sent.clear()
                    self.event("history_flushed", policy_samples=self.debug_count)
            elif self.phase == "first_action":
                left, right = self.initial_hands()
                self.send_decoder(np.zeros(64), left, right)
                if self.pending is not None:
                    self.active = self.pending
                    self.phase = "arming"
                    self.arm_at = now
                    self.debug_count, self.last_debug_index = 0, None
                    self.event("first_action", inference_s=self.active["inference_s"])
            elif self.phase == "arming":
                self.send_decoder(self.active["token"], self.active["left"], self.active["right"])
                if (
                    self.debug_count >= 2
                    and self.env.unitree_bridge.command_received_at > self.arm_at
                ):
                    self.observations.last_action[:] = self.active["action"]
                    self.last_action_sequence = self.active["sequence"]
                    self.pending = None
                    self.phase = "running"
                    self.next_tick = 0.02
                    if self.reward_value is not None:
                        self.reward_value.sample(
                            self.episode, 0, self.task, self.observations.contact_forces(self.data)
                        )
                    self.event("running")
            if self.phase == "first_action":
                # Reset history rather than accumulating repeated wait reads.
                self.observations.history = None
                self.publish_observation()
            return False
        if self.data.time + 1e-9 >= self.duration:
            self.finish_episode(timeout=True)
            return False
        policy_tick = self.data.time + 1e-9 >= self.next_tick
        if policy_tick:
            # mj_step integrates qpos/qvel after computing its derived body
            # poses. Refresh them so joint, frame and contact observations all
            # describe the same current MuJoCo state.
            mujoco.mj_forward(self.model, self.data)
            self.step_count += 1
            self.update_target_distance()
            contacts = self.observations.contact_forces(self.data)
            forces, table = contacts
            self.task.update(
                self.step_count, np.linalg.norm(forces, axis=1).sum(), np.linalg.norm(table),
                self.data.xpos[self.observations.obj],
            )
            for name, elapsed in self.task.events.items():
                if name not in self.reported_events:
                    self.event(name, task_seconds=elapsed)
                    self.reported_events.add(name)
            # This observation describes the interval just simulated. Its last
            # action must not be replaced by a newly arriving, unapplied action.
            self.publish_observation()
            if self.reward_value is not None:
                self.reward_value.sample(self.episode, self.step_count, self.task, contacts)
            self.next_tick += 0.02
        accepted = False
        if self.pending is not None:
            # Forward at the next 200 Hz physics tick, without waiting another
            # 20 ms policy period. C++ still consumes at its unchanged 50 Hz.
            if now - self.sent.get(self.pending["sequence"], -float("inf")) <= 0.15:
                self.active = self.pending
                self.last_action_sequence = self.active["sequence"]
                accepted = True
            self.pending = None
        if accepted or policy_tick:
            self.send_decoder(self.active["token"], self.active["left"], self.active["right"])
            self.observations.last_action[:] = self.active["action"]
        if now - self.last_report >= 5:
            self.event(
                "timing",
                action_age_ms=1000 * (now - self.active["observation_time"]),
                phase=self.phase,
                hand_force=float(self.observations.contacts(self.data)[0].sum()),
                robot_position=self.data.xpos[self.observations.pelvis].tolist(),
                object_position=self.data.xpos[self.observations.obj].tolist(),
            )
            self.last_report = now
        return True

    def close(self):
        if self.reset_executor is not None:
            self.reset_executor.shutdown(wait=True, cancel_futures=True)
        for stream in (self.states, self.actions, self.decoder, self.debug):
            stream.close(0)
        self.context.term()
        if self.log:
            self.log.close()
