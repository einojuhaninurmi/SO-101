"""Offline demonstration action selection and a validation-only execution boundary."""

from dataclasses import dataclass

import numpy as np
from PIL import Image


def encode_cameras(images):
    """A fast appearance baseline with a separate RGB thumbnail per camera."""
    features = []
    for image in images:
        array = np.asarray(image)
        if array.ndim != 3:
            raise ValueError("Expected a color camera frame")
        if array.shape[0] == 3 and array.shape[-1] != 3:
            array = array.transpose(1, 2, 0)
        if array.shape[-1] != 3 or not np.isfinite(array).all():
            raise ValueError("Expected finite RGB camera data")
        if np.issubdtype(array.dtype, np.floating) and array.max() <= 1:
            array = array * 255
        thumbnail = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8)).resize(
            (16, 16), Image.Resampling.BILINEAR
        )
        features.append(np.asarray(thumbnail, dtype=np.float32).reshape(-1) / 255)
    return np.stack(features)


@dataclass
class Selection:
    frame: int
    visual_error: float
    action: np.ndarray


class DemonstrationController:
    def __init__(self, demo, lookahead=4, max_visual_error=0.18):
        if lookahead < 1 or not 0 <= max_visual_error <= 1:
            raise ValueError("Invalid matching configuration")
        self.demo = demo
        self.lookahead = lookahead
        self.max_visual_error = max_visual_error
        self.cursor = 0
        self.scale = np.maximum(np.ptp(demo.states, axis=0), 1e-6)

    def select(self, features, state):
        if features.shape != self.demo.features.shape[1:] or state.shape != self.demo.states.shape[1:]:
            raise ValueError("Observation features do not match the recorded episode")
        if not np.isfinite(features).all() or not np.isfinite(state).all():
            raise ValueError("Invalid observation")
        candidates = slice(self.cursor, self.cursor + self.lookahead + 1)
        visual = np.abs(self.demo.features[candidates] - features).mean(axis=(1, 2))
        joint = np.minimum(np.abs(self.demo.states[candidates] - state) / self.scale, 1).mean(axis=1)
        offset = int(np.argmin(visual + 0.1 * joint))
        error = float(visual[offset])
        if error > self.max_visual_error:
            return None
        self.cursor += offset
        return Selection(self.cursor, error, self.demo.actions[self.cursor].copy())


class DryRunExecution:
    """Collect proposed actions and reject invalid targets. Has no hardware handle."""

    def __init__(self, reference):
        self.reference = reference
        self.minimum = reference.actions.min(axis=0)
        self.maximum = reference.actions.max(axis=0)
        self.planned = []

    def send(self, action, timestamp):
        if action.shape != self.minimum.shape or not np.isfinite(action).all():
            raise ValueError("Invalid proposed action")
        if np.any(action < self.minimum) or np.any(action > self.maximum):
            raise ValueError("Proposed action leaves the demonstration's recorded range")
        if not np.isfinite(timestamp) or (self.planned and timestamp <= self.planned[-1][0]):
            raise ValueError("Invalid or non-increasing observation timestamp")
        self.planned.append((timestamp, action.copy()))
