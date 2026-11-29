from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from opensportslib.core.trainer.localization_trainer import Evaluator
from opensportslib.core.utils.load_annotations import (
    annotationstoe2eformat,
    expand_localization_intervals,
)
from opensportslib.core.utils.video_processing import get_stride, read_fps
from opensportslib.datasets.localization_dataset import FrameReader


def _record(status="verified"):
    return {
        "id": "sample-01",
        "inputs": [{"type": "video", "path": "videos/sample.mp4"}],
        "metadata": {
            "annotation_status": status,
            "intervals": [
                {
                    "period": "segment_a",
                    "start_time_ms": 10_000,
                    "end_time_ms": 12_000,
                },
                {
                    "period": "segment_b",
                    "start_time_ms": 20_000,
                    "end_time_ms": 22_000,
                },
            ],
        },
        "events": [
            {"head": "Actions", "label": "Action", "position_ms": 10_500},
            {"head": "Actions", "label": "Action", "position_ms": 20_500},
        ],
    }


def _document(records):
    return {
        "version": "2.0",
        "task": "localization",
        "metadata": {
            "interval_semantics": "half-open [start_time_ms, end_time_ms)"
        },
        "labels": {"Actions": {"labels": ["Action"]}},
        "data": records,
    }


def test_expand_localization_intervals_rebases_half_open_events():
    segments = expand_localization_intervals(_record())

    assert [segment["period"] for segment in segments] == [
        "segment_a",
        "segment_b",
    ]
    assert [segment["events"][0]["position_ms"] for segment in segments] == [
        500,
        500,
    ]
    assert segments[0]["logical_path"].endswith(
        "sample.interval-01-segment_a.mp4"
    )
    assert segments[1]["logical_path"].endswith(
        "sample.interval-02-segment_b.mp4"
    )

    invalid = _record()
    invalid["events"].append(
        {"head": "Actions", "label": "Action", "position_ms": 12_000}
    )
    with pytest.raises(ValueError, match="outside its declared"):
        expand_localization_intervals(invalid)


def test_expand_localization_intervals_preserves_legacy_and_omits_excluded():
    legacy = _record()
    del legacy["metadata"]["intervals"]

    segments = expand_localization_intervals(legacy)

    assert len(segments) == 1
    assert segments[0]["logical_path"] == "videos/sample.mp4"
    assert segments[0]["start_time_ms"] == 0
    assert segments[0]["end_time_ms"] is None
    assert segments[0]["events"] == legacy["events"]

    excluded = {
        "id": "known-bad-record",
        "metadata": {"annotation_status": "excluded", "intervals": []},
    }
    assert expand_localization_intervals(excluded) == []


class _MetadataCapture:
    def __init__(self, *_):
        self.released = False

    def isOpened(self):
        return True

    def get(self, key):
        return {
            cv2.CAP_PROP_FRAME_WIDTH: 398,
            cv2.CAP_PROP_FRAME_HEIGHT: 224,
            cv2.CAP_PROP_FPS: 25.0,
            cv2.CAP_PROP_FRAME_COUNT: 300_000,
        }[key]

    def release(self):
        self.released = True


@pytest.fixture
def annotation_media(tmp_path):
    path = tmp_path / "videos/sample.mp4"
    path.parent.mkdir()
    path.touch()


@pytest.mark.usefixtures("annotation_media")
@pytest.mark.parametrize("extract_fps,expected", [(-1, 0), (25, 1)])
def test_native_annotations_preserve_frame_zero_and_legacy_resampling(tmp_path, monkeypatch, extract_fps, expected):
    row = _record()
    row["metadata"].pop("intervals")
    row["events"] = [{"label": "Action", "position_ms": 0, "frame": 0}]
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(_document([row])))
    monkeypatch.setattr(cv2, "VideoCapture", _MetadataCapture)
    labels, _ = annotationstoe2eformat(str(path), str(tmp_path), 25, extract_fps, False)
    assert labels[0]["events"] == [{"frame": expected, "label": "Action"}]
    assert labels[0]["num_frames"] == 300_000


@pytest.mark.usefixtures("annotation_media")
def test_native_interval_annotations_use_source_frames_without_timestamp_roundtrip(tmp_path, monkeypatch):
    row = _record()
    for event, frame in zip(row["events"], [263, 513]):
        event.update(frame=13, source_frame=frame)
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(_document([row])))
    monkeypatch.setattr(cv2, "VideoCapture", _MetadataCapture)
    labels, _ = annotationstoe2eformat(str(path), str(tmp_path), 25, -1, False)
    assert [r["events"][0]["frame"] for r in labels] == [13, 13]
    assert [r["num_frames"] for r in labels] == [50, 50]
    row["events"][0].pop("frame")
    path.write_text(json.dumps(_document([row])))
    with pytest.raises(ValueError, match="explicit frame"):
        annotationstoe2eformat(str(path), str(tmp_path), 25, -1, False)


@pytest.mark.usefixtures("annotation_media")
def test_precise_evaluator_scores_in_memory_and_saved_osl_manifests(tmp_path, monkeypatch):
    from opensportslib.apis import Config
    from opensportslib.core.config.runtime_adapter import dict_to_namespace
    from opensportslib.metrics import localization_metric

    monkeypatch.setattr(cv2, "VideoCapture", _MetadataCapture)
    monkeypatch.setattr(localization_metric, "log_table_wandb", lambda **kwargs: None)
    row = _record()
    row["metadata"].pop("intervals")
    row["events"] = [{"label": "Action", "position_ms": 0, "frame": 0}]
    path = tmp_path / "truth.json"
    path.write_text(json.dumps(_document([row])))
    document = Config.from_file("opensportslib/configs/localization/e2espot/tennis_small_rgb.yaml").get_config()
    document["DATA"]["common"]["splits"]["test"].update(annotation_path=str(path), source_path=str(tmp_path))
    cfg = dict_to_namespace(document)
    evaluator = Evaluator(cfg, "evaluate_pred_E2E")
    predictions = {"data": [{"id": row["id"], "inputs": row["inputs"], "events": [{"label": "Action", "frame": 2, "confidence": .9}]}]}
    scores = evaluator.evaluate(cfg.DATA.common.splits.test, predictions)
    assert scores["none"]["tolerances"]["1"]["mAP"] == 0
    assert scores["none"]["tolerances"]["2"]["mAP"] == 1
    saved = tmp_path / "predictions.json"
    saved.write_text(json.dumps(predictions))
    assert evaluator.evaluate(cfg.DATA.common.splits.test, saved) == scores


def test_annotation_loader_expands_intervals_and_source_bounds(
    tmp_path, monkeypatch
):
    annotation_path = tmp_path / "annotations.json"
    annotation_path.write_text(json.dumps(_document([_record()])))
    video_path = tmp_path / "videos" / "sample.mp4"
    video_path.parent.mkdir()
    video_path.touch()
    monkeypatch.setattr(cv2, "VideoCapture", _MetadataCapture)

    labels, task_name = annotationstoe2eformat(
        str(annotation_path), str(tmp_path), 25, 2, False
    )

    assert task_name == "Actions"
    assert len(labels) == 2
    assert [item["annotation_status"] for item in labels] == [
        "verified",
        "verified",
    ]
    assert labels[0]["source_start_frame"] == 250
    assert labels[0]["source_end_frame"] == 300
    assert labels[0]["num_frames_base"] == 50
    assert labels[0]["events"] == [{"frame": 1, "label": "Action"}]

    with pytest.raises(ValueError, match="requires the OpenCV backend"):
        annotationstoe2eformat(
            str(annotation_path), str(tmp_path), 25, 2, True
        )


class _FrameCapture:
    instances = []

    def __init__(self, *_):
        self.position = 0
        self.released = False
        self.seek_positions = []
        self.read_positions = []
        self.grab_positions = []
        self.__class__.instances.append(self)

    def get(self, key):
        return {
            cv2.CAP_PROP_FPS: 10.0,
            cv2.CAP_PROP_FRAME_COUNT: 100,
        }.get(key, 0)

    def set(self, key, value):
        assert key == cv2.CAP_PROP_POS_FRAMES
        self.position = int(value)
        self.seek_positions.append(self.position)
        return True

    def read(self):
        if self.position >= 100:
            return False, None
        self.read_positions.append(self.position)
        self.position += 1
        return True, np.zeros((2, 2, 3), dtype=np.uint8)

    def grab(self):
        if self.position >= 100:
            return False
        self.grab_positions.append(self.position)
        self.position += 1
        return True

    def release(self):
        self.released = True


def test_frame_reader_seeks_and_stops_inside_interval(monkeypatch):
    _FrameCapture.instances.clear()
    monkeypatch.setattr(cv2, "VideoCapture", _FrameCapture)
    reader = FrameReader(
        "rgb",
        crop_transform=None,
        img_transform=lambda image: image,
        same_transform=False,
        sample_fps=2,
        TARGET_HEIGHT=2,
        TARGET_WIDTH=2,
    )

    frames = reader.load_frames_ocv(
        "unused.mp4",
        -1,
        5,
        pad=True,
        source_start_frame=20,
        source_end_frame=50,
    )

    capture = _FrameCapture.instances[-1]
    assert frames.shape == (6, 3, 2, 2)
    assert capture.seek_positions == [20]
    assert min(capture.read_positions) == 20
    assert max(capture.read_positions) < 50
    assert capture.grab_positions


def test_ntsc_video_uses_five_fps_for_annotations_and_decoding(
    tmp_path, monkeypatch
):
    class NTSCMetadata(_MetadataCapture):
        def get(self, key):
            if key == cv2.CAP_PROP_FPS:
                return 30000 / 1001
            return super().get(key)

    class NTSCFrames(_FrameCapture):
        def get(self, key):
            if key == cv2.CAP_PROP_FPS:
                return 30000 / 1001
            return super().get(key)

    assert get_stride(30000 / 1001, 5) == 6
    assert read_fps(30000 / 1001, 5) == pytest.approx(30000 / 1001 / 6)
    assert get_stride(25, 2) == 12  # Preserve non-NTSC truncation.

    record = _record()
    del record["metadata"]["intervals"]
    record["events"] = [
        {"head": "Actions", "label": "Action", "position_ms": 60_000}
    ]
    annotation_path = tmp_path / "annotations.json"
    annotation_path.write_text(json.dumps(_document([record])))
    video_path = tmp_path / "videos" / "sample.mp4"
    video_path.parent.mkdir()
    video_path.touch()
    monkeypatch.setattr(cv2, "VideoCapture", NTSCMetadata)

    labels, _ = annotationstoe2eformat(
        str(annotation_path), str(tmp_path), 30, 5, False
    )
    assert labels[0]["fps"] == pytest.approx(30000 / 1001 / 6)
    assert labels[0]["events"] == [{"frame": 299, "label": "Action"}]

    NTSCFrames.instances.clear()
    monkeypatch.setattr(cv2, "VideoCapture", NTSCFrames)
    reader = FrameReader(
        "rgb",
        crop_transform=None,
        img_transform=lambda image: image,
        same_transform=False,
        sample_fps=5,
        TARGET_HEIGHT=2,
        TARGET_WIDTH=2,
    )
    frames = reader.load_frames_ocv("unused.mp4", 0, 3)
    assert frames.shape == (3, 3, 2, 2)
    assert NTSCFrames.instances[-1].read_positions == [0, 6, 12]
    assert NTSCFrames.instances[-1].grab_positions == [
        1, 2, 3, 4, 5, 7, 8, 9, 10, 11
    ]


def test_frame_reader_can_preserve_aspect_ratio_before_crop():
    reader = FrameReader(
        "rgb",
        crop_transform=None,
        img_transform=lambda image: image,
        same_transform=False,
        TARGET_HEIGHT=224,
        TARGET_WIDTH=398,
        preserve_aspect_ratio=True,
    )

    four_by_three = np.zeros((224, 298, 3), dtype=np.uint8)
    sixteen_by_nine = np.zeros((224, 398, 3), dtype=np.uint8)
    scaled_four_by_three = np.zeros((448, 596, 3), dtype=np.uint8)

    assert reader._resize_frame_ocv(four_by_three).shape == (224, 298, 3)
    assert reader._resize_frame_ocv(sixteen_by_nine).shape == (224, 398, 3)
    assert reader._resize_frame_ocv(scaled_four_by_three).shape == (224, 298, 3)


def test_v2_evaluator_scores_only_verified_logical_intervals(tmp_path):
    verified = _record()
    unlabeled = _record(status="unlabeled")
    unlabeled["id"] = "adaptation-only"
    unlabeled["inputs"][0]["path"] = "videos/adaptation-only.mp4"
    unlabeled["events"] = []
    document = _document([verified, unlabeled])
    annotation_path = tmp_path / "annotations.json"
    annotation_path.write_text(json.dumps(document))

    prediction_items = []
    for record in (verified, unlabeled):
        for segment in expand_localization_intervals(record):
            events = []
            if segment["annotation_status"] == "verified":
                events.append(
                    {
                        "head": "Actions",
                        "label": "Action",
                        "frame": 1,
                        "position_ms": 500,
                        "confidence": 0.9,
                    }
                )
            else:
                events.append(
                    {
                        "head": "Actions",
                        "label": "Action",
                        "frame": 1,
                        "position_ms": 500,
                        "confidence": 1.0,
                    }
                )
            prediction_items.append(
                {
                    "inputs": [
                        {
                            "type": "video",
                            "path": segment["logical_path"],
                            "fps": 2.0,
                        }
                    ],
                    "events": events,
                }
            )

    predictions_path = tmp_path / "predictions.json"
    predictions_path.write_text(
        json.dumps({"version": "2.0", "data": prediction_items})
    )
    evaluator = object.__new__(Evaluator)
    evaluator.extract_fps = 2
    cfg = SimpleNamespace(
        annotation_path=str(annotation_path), classes=["Action"]
    )

    result = evaluator.evaluate_common_JSON(
        cfg, str(predictions_path), metric="at1"
    )

    assert "Average mAP" in result
    assert "Average mAP    100" in result


def test_v2_evaluator_counts_missing_verified_interval_as_empty(tmp_path):
    annotation_path = tmp_path / "annotations.json"
    annotation_path.write_text(json.dumps(_document([_record()])))

    first_segment = expand_localization_intervals(_record())[0]
    predictions_path = tmp_path / "predictions.json"
    predictions_path.write_text(
        json.dumps(
            {
                "version": "2.0",
                "data": [
                    {
                        "inputs": [
                            {
                                "type": "video",
                                "path": first_segment["logical_path"],
                                "fps": 2.0,
                            }
                        ],
                        "events": [
                            {
                                "label": "Action",
                                "frame": 1,
                                "position_ms": 500,
                                "confidence": 0.9,
                            }
                        ],
                    }
                ],
            }
        )
    )
    evaluator = object.__new__(Evaluator)
    evaluator.extract_fps = 2
    cfg = SimpleNamespace(
        annotation_path=str(annotation_path), classes=["Action"]
    )

    result = evaluator.evaluate_common_JSON(
        cfg, str(predictions_path), metric="at1"
    )

    assert "Average mAP" in result
    assert "Average mAP  54.55" in result


@pytest.fixture
def boundary_reader(monkeypatch):
    class BrightCapture(_FrameCapture):
        def read(self):
            ok, frame = super().read()
            if ok:
                frame.fill(127)
            return ok, frame

    _FrameCapture.instances.clear()
    monkeypatch.setattr(cv2, "VideoCapture", BrightCapture)
    return FrameReader("rgb", crop_transform=None, img_transform=lambda frame: frame,
                       same_transform=False, sample_fps=2, TARGET_HEIGHT=2, TARGET_WIDTH=2)


@pytest.mark.parametrize("start,end,bounds,message", [
    (2, 2, {}, "Invalid requested frame range"),
    (3, 2, {}, "Invalid requested frame range"),
    (0, 2, {"source_start_frame": 0}, "Both source"),
    (0, 2, {"source_end_frame": 10}, "Both source"),
    (0, 2, {"source_start_frame": -1, "source_end_frame": 10}, "Invalid source interval"),
    (0, 2, {"source_start_frame": 10, "source_end_frame": 10}, "Invalid source interval"),
    (0, 2, {"source_start_frame": 0, "source_end_frame": 101}, "Invalid source interval"),
    (25, 27, {}, "No frames read"),
])
def test_frame_reader_rejects_invalid_or_empty_ranges_and_releases_capture(boundary_reader, start, end, bounds, message):
    with pytest.raises(ValueError, match=message):
        boundary_reader.load_frames_ocv("unused.mp4", start, end, **bounds)
    assert _FrameCapture.instances[-1].released
    assert not _FrameCapture.instances[-1].read_positions


@pytest.mark.parametrize("pad", [False, True])
def test_frame_reader_end_padding_preserves_real_samples(boundary_reader, pad):
    frames = boundary_reader.load_frames_ocv("unused.mp4", 18, 23, pad=pad)
    assert frames.shape == ((5 if pad else 2), 3, 2, 2)
    assert frames[:2].count_nonzero() > 0
    if pad:
        assert frames[2:].count_nonzero() == 0
    assert _FrameCapture.instances[-1].read_positions == [90, 95]
    assert _FrameCapture.instances[-1].released
