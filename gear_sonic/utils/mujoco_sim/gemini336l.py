"""Gemini 336L nominal RGB projection for the G1 head camera."""

from functools import cache

WIDTH, HEIGHT = 512, 320
SIZE = (WIDTH, HEIGHT)
RGB_SHAPE = (HEIGHT, WIDTH, 3)
VERTICAL_FOV = 68.0
HORIZONTAL_FOV = 94.0


def uses_projection(model, camera_id):
    return not model.cam_sensorsize[camera_id].any() and model.cam_fovy[camera_id] == VERTICAL_FOV


def projection(params):
    """Square-pixel capture covering the entire asymmetric output frustum."""
    import numpy as np

    size = np.asarray(SIZE)
    center = (size - 1) / 2
    offset = np.asarray(params["principal_offset"])
    focal = size * .5 / np.tan(np.deg2rad([HORIZONTAL_FOV, VERTICAL_FOV]) * .5)
    focal *= params["focal_scale"]
    # Slightly widen the capture before remapping, so shifted edge pixels
    # always sample actual rays (no black padding or replicated borders).
    capture_focal = np.min(focal * center / (center + np.abs(offset)))
    scale = capture_focal / focal
    transform = np.column_stack((np.diag(scale), center - scale * (center + offset)))
    return float(capture_focal), transform


@cache
def _pixel_map():
    import numpy as np

    # The square-pixel renderer uses the 68° vertical FOV for both focal lengths.
    # Match the nominal 94° horizontal FOV about the pixel-center midpoint.
    fy = (HEIGHT / 2) / np.tan(np.deg2rad(VERTICAL_FOV / 2))
    fx = (WIDTH / 2) / np.tan(np.deg2rad(HORIZONTAL_FOV / 2))
    cx = (WIDTH - 1) / 2
    y, x = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    return (x - cx) * np.float32(fy / fx) + cx, y


def native_rgb336(rgb):
    import cv2

    if rgb.shape != RGB_SHAPE:
        raise ValueError(f"Expected Gemini 336L RGB shape {RGB_SHAPE}, got {rgb.shape}")
    return cv2.remap(rgb, *_pixel_map(), cv2.INTER_LINEAR)


def project_mujoco(model, config, rgb):
    if (config.get("mjcf_name") == "head_camera" and rgb.shape == RGB_SHAPE
            and uses_projection(model, model.camera("head_camera").id)):
        return native_rgb336(rgb)
    return rgb
