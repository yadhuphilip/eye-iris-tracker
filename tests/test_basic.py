"""Camera-free unit tests for eye_iris.py.

These run on a plain Linux runner: no webcam, no MediaPipe, no model download.
"""

from eye_iris import (
    EyeResult,
    MovementGraph,
    _eyes_by_side,
    _finalize_sides,
    parse_args,
)


def test_parse_args_defaults():
    args = parse_args([])
    assert args.engine == "mediapipe"
    assert args.view == "full"
    assert args.delay == 0.0
    assert args.width == 1280
    assert args.height == 720
    assert args.panel_size == 256
    assert args.record is False
    assert args.no_graph is False
    assert args.no_flip is False


def test_parse_args_flags():
    args = parse_args([
        "--engine", "opencv",
        "--view", "eyes-split",
        "--delay", "10",
        "--record",
        "--no-graph",
        "--no-flip",
        "--camera", "1",
    ])
    assert args.engine == "opencv"
    assert args.view == "eyes-split"
    assert args.delay == 10.0
    assert args.record is True
    assert args.no_graph is True
    assert args.no_flip is True
    assert args.camera == 1


def test_finalize_sides_by_x_position():
    eyes = [
        EyeResult(bbox=(0, 0, 10, 10), center=(20, 20), radius=2.0),
        EyeResult(bbox=(100, 0, 110, 10), center=(105, 20), radius=2.0),
    ]
    result = _finalize_sides(eyes, ref_x=64)
    assert result[0].side == "left" and result[0].label == "L"
    assert result[1].side == "right" and result[1].label == "R"


def test_eyes_by_side():
    eyes = [
        EyeResult(bbox=(0, 0, 10, 10), center=(20, 20), radius=2.0,
                  label="L", side="left"),
        EyeResult(bbox=(100, 0, 110, 10), center=(105, 20), radius=2.0,
                  label="R", side="right"),
    ]
    by_side = _eyes_by_side(eyes)
    assert set(by_side) == {"left", "right"}
    assert by_side["left"].center == (20, 20)
    assert by_side["right"].center == (105, 20)


def test_movement_graph_calibration():
    graph = MovementGraph(window=10, calibrate=0)
    graph.start_calibration(0)
    for i in range(5):
        graph.add(0.0, (100 + i, 200 + i))
    assert graph.baseline is not None
    assert graph.baseline[0] > 0
    assert graph.baseline[1] > 0


def test_movement_graph_prune():
    graph = MovementGraph(window=10, calibrate=0)
    graph.add(1.0, (100, 100))
    graph.add(2.0, (101, 101))
    graph.prune(1.5)
    assert len(graph.samples) == 1
    assert graph.samples[0][0] == 2.0
