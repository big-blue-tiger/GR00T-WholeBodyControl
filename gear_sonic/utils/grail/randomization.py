"""Lab100 episode parameters. Keep placement, sensors and inference on independent RNG streams."""

from collections import deque
import os

import numpy as np


def enabled():
    value = os.getenv("GRAIL_RANDOMIZE", "1")
    if value not in ("0", "1"):
        raise ValueError("GRAIL_RANDOMIZE must be 0 or 1")
    return value == "1"


def sample(seed):
    if not enabled():
        return None
    rng = np.random.default_rng([seed, 1])
    u = rng.uniform
    # Two passage lights followed by 22 task/spill pairs, in Lab100 light number order.
    lights = [[u(.55, 1.55), u(.8, 1.2, 3).tolist() if rng.random() < .5 else [1., 1., 1.]]
              for _ in range(24)]
    # Separate color draws keep camera and dynamics identical for paired seeds.
    color = np.random.default_rng([seed, 5])
    return dict(
        seed=seed, dome=u(400, 3000), lights=lights,
        white_balance=color.uniform(.82, 1.18, 2).tolist(),
        tints={key: color.uniform(1 - span, 1 + span, 3).tolist()
               for key, span in (("floor", .22), ("tabletop", .2), ("object", .12))},
        robot=[u(.15, .8), u(0, .45), u(.65, 1.35)],
        floor=[u(.75, 1.25), u(-.15, .15)], tabletop=[u(.7, 1.3), u(-.2, .2)],
        object=[u(.7, 1.3), u(-.25, .25)],
        camera_xyz=(u(-1, 1, 3) * [.03, .05, .03]).tolist(),
        camera_rpy=(u(-1, 1, 3) * [.08, .15, .08]).tolist(),
        focal_scale=u(.95, 1.05), principal_offset=u(-5, 5, 2).tolist(),
        mass=u(.05, .15), com_offset=u(-.002, .002, 3).tolist(),
        grasp_friction=u(2.5, 3.), table_friction=u(.6, 1.2),
        kp=u(.8, 1.2), kd=u(.8, 1.2), effort=u(.8, 1), hand_zero=u(-.02, .02, 14).tolist(),
        hand_delay=int(rng.integers(3)), rgb_delay=int(rng.integers(5)),
    )


def apply_physics(model, data, manifest, params):
    """Called before reset/replay on a model owned by this simulation slot."""
    import mujoco

    if not params:
        return
    obj = model.body("grail_object")
    obj.mass[0] = params["mass"]
    obj.ipos[:] = np.add(manifest["center_of_mass"], params["com_offset"])
    obj.inertia[:] = np.asarray(manifest["nominal_inertia"]) * (params["mass"] / .1)
    for i in range(model.npair):
        name = model.pair(i).name
        if name.startswith("grail_grasp_pair_"):
            model.pair_friction[i, :2] = params["grasp_friction"]
        elif name.startswith("grail_table_pair_"):
            model.pair_friction[i, :2] = params["table_friction"]
    for i, joint in enumerate(model.actuator_trnid[:, 0]):
        if "_hand_" in model.joint(joint).name:
            model.actuator_ctrlrange[i] = model.jnt_actfrcrange[joint] * params["effort"]
    mujoco.mj_setConst(model, data)


def observation_noise(params, count):
    """GR00T only. Preserve the original per-step random sequence on re-export."""
    if not params:
        return None
    rng = np.random.default_rng([params["seed"], 2])
    draws = rng.uniform(-1, 1, (count, 78))
    return np.concatenate((draws[:, :43] * .01, draws[:, -3:] * .05), axis=1)


def hand_command(command, params):
    """Apply calibration to a delayed hand-only command, never to the action label."""
    return dict(command, q=command["q"] + params["hand_zero"],
                kp=command["kp"] * params["kp"], kd=command["kd"] * params["kd"])


class RGBSensor:
    """One buffer per episode. Repeated reads of the same boundary reuse the same frame."""

    def __init__(self, params):
        self.seed = params["seed"]
        self.delay = params["rgb_delay"]
        self.balance = params.get("white_balance")
        self.frames = deque(maxlen=self.delay + 1)

    def __call__(self, step, rgb):
        import cv2

        if not self.frames or step != self.frames[-1][0]:
            rng = np.random.default_rng([self.seed, 3, step])
            if rng.random() < .2:
                size = int(rng.choice([3, 5, 7]))
                angle = rng.uniform(-np.pi, np.pi)
                radius = size // 2
                delta = np.rint(radius * np.array([np.cos(angle), np.sin(angle)])).astype(int)
                kernel = np.zeros((size, size), np.float32)
                cv2.line(kernel, tuple(radius - delta), tuple(radius + delta), 1)
                rgb = cv2.filter2D(rgb, -1, kernel / kernel.sum())
            if self.balance is not None or rng.random() < .25:
                red, blue = self.balance if self.balance is not None else rng.uniform(.9, 1.1, 2)
                rgb = cv2.multiply(rgb, (red, 1., blue, 1.))
            self.frames.append((step, rgb))
        # The live display may skip snapshots. Use the latest available past frame.
        while len(self.frames) > 1 and self.frames[1][0] <= step - self.delay:
            self.frames.popleft()
        return self.frames[0][1]
