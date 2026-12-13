"""Run one-shot comparisons entirely on saved data."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from controller import DemonstrationController, DryRunExecution, encode_cameras
from memory import DemonstrationMemory, load_episode


def synthetic():
    timestamps = np.arange(40) / 30
    states = np.stack([np.sin(timestamps + joint) for joint in range(6)], axis=1)
    features = []
    for index in range(len(timestamps)):
        frames = []
        for camera in range(3):
            frame = np.zeros((32, 32, 3), dtype=np.uint8)
            col = index // 2 + camera
            frame[8:16, col:col + 5, 0] = 255
            frames.append(frame)
        features.append(encode_cameras(frames))
    return DemonstrationMemory(
        timestamps, states, states.copy(), np.asarray(features),
        ("shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos",
         "wrist_roll.pos", "gripper.pos"),
        ("overhead", "wrist", "inspection"), 30,
    )


def evaluate(reference, query, mode, threshold, lookahead):
    if reference.joints != query.joints or reference.cameras != query.cameras:
        raise ValueError("Episode camera keys and joint order must match")
    controller = DemonstrationController(reference, lookahead, threshold)
    output = DryRunExecution(reference)
    rows, errors = [], []
    started = perf_counter()
    for index, timestamp in enumerate(query.timestamps):
        if mode == "match":
            selection = controller.select(query.features[index], query.states[index])
            if selection is None:
                break
            selected, visual_error, action = selection.frame, selection.visual_error, selection.action
        else:
            elapsed = timestamp - query.timestamps[0]
            selected = int(np.searchsorted(reference.timestamps - reference.timestamps[0], elapsed + 1e-7,
                                           side="right") - 1)
            if elapsed > reference.timestamps[-1] - reference.timestamps[0] + 1e-7:
                break
            visual_error, action = None, reference.actions[selected]
        output.send(action, timestamp)
        error = float(np.abs(action - query.actions[index]).mean())
        errors.append(error)
        rows.append([mode, index, float(timestamp), selected, visual_error, error, *action])
    return rows, {
        "mode": mode,
        "observation_frames": len(query.timestamps),
        "proposed_actions": len(rows),
        "last_selected_frame": rows[-1][3] if rows else None,
        "completed_offline": len(rows) == len(query.timestamps),
        "reached_demo_end": bool(rows and rows[-1][3] == len(reference.timestamps) - 1),
        "mean_recorded_action_error": float(np.mean(errors)) if errors else None,
        "offline_processing_seconds": round(perf_counter() - started, 6),
        "demonstrations": 1,
        "fine_tuned_by_this_tool": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, help="Extracted LeRobot export containing meta/info.json")
    source.add_argument("--self-test", action="store_true")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--query-episode", type=int)
    parser.add_argument("--query-dataset", type=Path)
    parser.add_argument("--threshold", type=float, default=0.18)
    parser.add_argument("--lookahead", type=int, default=4)
    parser.add_argument("--csv", type=Path, help="Optional proposed action trace")
    args = parser.parse_args()
    if args.self_test and (args.query_episode is not None or args.query_dataset is not None):
        parser.error("Query options require a real dataset")
    if args.query_dataset and args.query_episode is None:
        parser.error("--query-dataset requires --query-episode")
    if args.self_test:
        reference = query = synthetic()
    else:
        reference = load_episode(args.dataset, args.episode, encode_cameras)
        query = reference
        if args.query_episode is not None:
            query = load_episode(args.query_dataset or args.dataset, args.query_episode, encode_cameras)
    all_rows = []
    for mode in ("replay", "match"):
        rows, summary = evaluate(reference, query, mode, args.threshold, args.lookahead)
        all_rows.extend(rows)
        print(json.dumps(summary))
        if args.self_test:
            assert summary["completed_offline"] and summary["mean_recorded_action_error"] < 1e-8
    if args.self_test:
        delayed = DemonstrationController(reference)
        for index in (0, 0, 1, 3, 3):
            choice = delayed.select(reference.features[index], reference.states[index])
            assert choice is not None and choice.frame == index
        controller = DemonstrationController(reference, max_visual_error=0.01)
        assert controller.select(np.ones_like(reference.features[0]), reference.states[0]) is None
        boundary = DryRunExecution(reference)
        boundary.send(reference.actions[0], 0.0)
        try:
            boundary.send(reference.actions[0], 0.0)
        except ValueError:
            pass
        else:
            raise AssertionError("Repeated timestamp was accepted")
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["mode", "query_frame", "timestamp_s", "demo_frame", "visual_error",
                             "recorded_action_mae", *reference.joints])
            writer.writerows(all_rows)


if __name__ == "__main__":
    main()
