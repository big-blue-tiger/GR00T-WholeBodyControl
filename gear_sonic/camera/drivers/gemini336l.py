"""Orbbec Gemini 336L full-frame RGB input for the composed camera server."""

import time

import cv2
import numpy as np

from gear_sonic.camera.sensor import Sensor
from gear_sonic.camera.sensor_server import ImageMessageSchema
from gear_sonic.utils.mujoco_sim.gemini336l import SIZE


def decode_rgb(data):
    """Downsample the sensor MJPEG once, without the simulator's FOV correction."""
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (800, 1280, 3):
        raise ValueError("Gemini 336L requires a valid 1280x800 MJPEG frame")
    small = cv2.resize(bgr, SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


class Gemini336LSensor(Sensor):
    def __init__(self, device_id=None):
        import pyorbbecsdk as ob

        self.context = ob.Context()
        devices = self.context.query_devices()
        matches = {
            devices.get_device_serial_number_by_index(i): i
            for i in range(devices.get_count())
            if "336L" in devices.get_device_name_by_index(i).upper()
        }
        if device_id is None and len(matches) == 1:
            device_id = next(iter(matches))
        if device_id not in matches:
            raise RuntimeError(f"Select one Gemini 336L with --ego-view-device-id from {list(matches)}")
        device = devices.get_device_by_index(matches[device_id])
        self.pipeline = ob.Pipeline(device)
        profiles = self.pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        profile = profiles.get_video_stream_profile(1280, 800, ob.OBFormat.MJPG, 60)
        if (profile.get_width(), profile.get_height(), profile.get_fps()) != (1280, 800, 60):
            raise RuntimeError("Gemini 336L requires 1280x800 MJPEG at 60 Hz")
        config = ob.Config()
        config.enable_stream(profile)
        self.pipeline.start(config)

    def read(self):
        frames = self.pipeline.wait_for_frames(1000)
        frame = frames.get_color_frame() if frames is not None else None
        if frame is None:
            return None
        now = time.time()
        stamp = frame.get_system_timestamp_us() * 1e-6
        if abs(stamp - now) > 5:
            stamp = now
        return {"images": {"ego_view": decode_rgb(frame.get_data())}, "timestamps": {"ego_view": stamp}}

    def serialize(self, data):
        return ImageMessageSchema(**data).serialize()

    def close(self):
        self.pipeline.stop()
