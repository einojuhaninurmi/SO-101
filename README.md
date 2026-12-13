# SO-101 Brick Inspection — Junction 2026

South Mafia Robotics' prototype for the Intel Physical AI Challenge at Junction 2026.

The project explored a robot-assisted inspection workflow: pick a brick from
an input tray, rotate it for inspection, and move it toward a sorting tray.
The station used an SO-101 leader/follower pair and three camera views.

## Project work

- Recorded teleoperated demonstrations with Physical AI Studio and LeRobot.
- Trained ACT and Pi0.5 policies using Modal H100 resources.
- Ran robot-policy inference through OpenVINO on an Intel iGPU.
- Evaluated PatchCore anomaly detection separately on clean and marked brick crops.

The [technical report](docs/technical-report.pdf) describes the experiments,
observations and remaining integration work. The robot-motion pipeline and
PatchCore detector were evaluated as separate components.

## Included code: offline demonstration baseline

`junction_one_shot` compares two ways of proposing joint targets from one
recorded reference episode:

| Method | Selection |
| --- | --- |
| Timed replay | Select recorded actions using elapsed time |
| Visual matching | Match camera thumbnails and joint state within a forward-only frame window |

The tool reads three camera streams plus joint states/actions from a LeRobot
export. It reports frame coverage and error against recorded query actions,
and can write a CSV trace.

Execution is dry-run: proposed actions are validated and collected in memory.
Offline action error measures agreement with a recording, not physical sorting
success.

## Run the self-test

Use Python 3.10 or newer:

```sh
python -m pip install -r requirements.txt
python junction_one_shot/evaluate.py --self-test
```

This generates synthetic observations and checks replay, matching, rejection
of visually dissimilar inputs, and timestamp validation. It requires no robot
connection or dataset download.

## Evaluate a recorded episode

Use the Python environment from your Physical AI Studio installation so the
LeRobot reader matches the export. The Junction checkout uses LeRobot 0.6.0.

```sh
python junction_one_shot/evaluate.py --dataset path/to/export --episode 0
python junction_one_shot/evaluate.py --dataset path/to/export --episode 0 --query-episode 1 --csv outputs/comparison.csv
```

Create the `outputs` directory before requesting CSV output. The dataset path
must contain `meta/info.json`. Reference and query episodes must use the same
camera keys and joint order. CSV output refuses to overwrite an existing file.

## Files

- `junction_one_shot/memory.py`: episode loading and data validation.
- `junction_one_shot/controller.py`: camera features, matching and dry-run action validation.
- `junction_one_shot/evaluate.py`: replay/matching comparison and self-test.
- `docs/technical-report.pdf`: project report.

## Scope

The included tool is an offline baseline. Physical use needs a separately
validated robot interface, calibrated joint limits, motion bounds and an
emergency-stop path. Recorded action ranges are not hardware safety limits.

## Acknowledgements

The project used [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio)
and [LeRobot](https://github.com/huggingface/lerobot). Physical AI Studio is an
external Apache-2.0 project; this repository contains the project report and
the standalone offline comparison tool.
