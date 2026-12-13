"""Read one Studio episode through the same LeRobot reader Studio uses."""

from dataclasses import dataclass
import json

import numpy as np


@dataclass
class DemonstrationMemory:
    timestamps: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    features: np.ndarray
    joints: tuple[str, ...]
    cameras: tuple[str, ...]
    fps: float

    def __post_init__(self):
        count = len(self.timestamps)
        if count < 3 or not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Need at least three frames and a positive recording FPS")
        if self.timestamps.shape != (count,) or np.any(np.diff(self.timestamps) <= 0):
            raise ValueError("Timestamps must increase strictly")
        if self.states.shape != (count, len(self.joints)) or self.actions.shape != self.states.shape:
            raise ValueError("State and action dimensions must match the recorded joint names")
        if len(self.cameras) != 3 or len(set(self.cameras)) != 3 or len(set(self.joints)) != len(self.joints):
            raise ValueError("Expected three distinct cameras and unique joint names")
        if self.features.ndim != 3 or self.features.shape[:2] != (count, len(self.cameras)):
            raise ValueError("Missing camera features")
        if not all(np.isfinite(x).all() for x in (self.timestamps, self.states, self.actions, self.features)):
            raise ValueError("Episode contains non-finite values")


def load_episode(root, episode, encoder):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    spec = info["features"]
    joints = tuple(spec["observation.state"]["names"])
    if joints != tuple(spec["action"]["names"]):
        raise ValueError("State and action joint names differ")
    cameras = tuple(key for key in spec if key.startswith("observation.images."))
    if len(cameras) != 3:
        raise ValueError(f"Expected three cameras in the export, found {cameras}")
    dataset = LeRobotDataset("local/junction", root=root, episodes=[episode])
    timestamps, states, actions, features = [], [], [], []
    for index in range(len(dataset)):
        frame = dataset[index]
        if int(frame["episode_index"]) != episode:
            raise ValueError("Reader returned a frame from a different episode")
        timestamps.append(float(frame["timestamp"]))
        states.append(np.asarray(frame["observation.state"], dtype=float))
        actions.append(np.asarray(frame["action"], dtype=float))
        features.append(encoder([frame[key] for key in cameras]))
    return DemonstrationMemory(
        np.asarray(timestamps), np.asarray(states), np.asarray(actions),
        np.asarray(features), joints, cameras, float(info["fps"]),
    )
