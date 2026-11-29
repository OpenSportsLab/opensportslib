import json
import os
import tqdm
import logging
import cv2
import math
import copy
import numpy as np
import torch
from opensportslib.core.utils.video_processing import get_stride, read_fps, get_num_frames
from opensportslib.core.utils.config import load_json
from collections import defaultdict


def select_annotation_head(document, requested=None):
    heads = document["labels"]
    selected = requested or ("action" if "action" in heads else next(iter(heads)) if len(heads) == 1 else None)
    if selected not in heads:
        raise ValueError(f"Select annotation_head from {list(heads)}; got {requested!r}")
    return selected


LOCALIZATION_ANNOTATION_STATUSES = {"verified", "unlabeled", "excluded"}


def _localization_video_input(record):
    inputs = [
        item
        for item in record.get("inputs", [])
        if item.get("type") in {"video", "features"} and item.get("path")
    ]
    if len(inputs) != 1:
        raise ValueError(
            "Localization records require exactly one video input, "
            f"got {len(inputs)} for {record.get('id', '<unknown>')!r}."
        )
    return inputs[0]


def _interval_logical_path(source_path, period, index):
    stem, suffix = os.path.splitext(source_path)
    safe_period = "".join(
        character if character.isalnum() or character in {"-", "_"} else "_"
        for character in str(period)
    ).strip("_")
    if not safe_period:
        safe_period = f"interval_{index + 1}"
    return f"{stem}.interval-{index + 1:02d}-{safe_period}{suffix}"


def expand_localization_intervals(record):
    """Expand one OSL JSON localization record into logical video segments.

    OSL interval timestamps are absolute milliseconds on the physical video and
    use half-open ``[start_time_ms, end_time_ms)`` semantics. Events returned by
    this function are rebased to the start of their logical segment. Records
    without intervals preserve the historical full-video behavior.

    ``verified`` and ``unlabeled`` records are returned for inference, while
    ``excluded`` records produce no segments. Evaluators can additionally keep
    only the returned ``verified`` segments.
    """

    metadata = dict(record.get("metadata") or {})
    status = metadata.get(
        "annotation_status", record.get("annotation_status", "verified")
    )
    if status not in LOCALIZATION_ANNOTATION_STATUSES:
        raise ValueError(
            f"Unknown localization annotation_status={status!r} for "
            f"{record.get('id', '<unknown>')!r}."
        )
    if status == "excluded":
        return []

    video_input = _localization_video_input(record)
    source_path = str(video_input["path"])
    events = [copy.deepcopy(event) for event in record.get("events", [])]
    intervals = metadata.get("intervals", record.get("intervals"))
    if video_input.get("type") == "features" and intervals is not None:
        raise ValueError("Feature localization inputs require whole-half records without intervals")
    if intervals is None:
        return [
            {
                "id": record.get("id", source_path),
                "logical_path": source_path,
                "source_path": source_path,
                "start_time_ms": 0,
                "end_time_ms": None,
                "period": None,
                "annotation_status": status,
                "events": events,
            }
        ]
    if not intervals:
        raise ValueError(
            f"Included localization record {record.get('id', source_path)!r} "
            "has an empty intervals list."
        )

    normalized_intervals = []
    previous_end = -1
    for index, interval in enumerate(intervals):
        if "start_time_ms" not in interval or "end_time_ms" not in interval:
            raise ValueError(
                f"Interval {index} for {record.get('id', source_path)!r} must "
                "define start_time_ms and end_time_ms."
            )
        start_time_ms = int(interval["start_time_ms"])
        end_time_ms = int(interval["end_time_ms"])
        if start_time_ms < 0 or end_time_ms <= start_time_ms:
            raise ValueError(
                f"Invalid half-open interval [{start_time_ms}, {end_time_ms}) "
                f"for {record.get('id', source_path)!r}."
            )
        if start_time_ms < previous_end:
            raise ValueError(
                f"Intervals overlap or are out of order for "
                f"{record.get('id', source_path)!r}."
            )
        previous_end = end_time_ms
        normalized_intervals.append(
            {
                "period": interval.get("period", f"interval_{index + 1}"),
                "start_time_ms": start_time_ms,
                "end_time_ms": end_time_ms,
            }
        )

    assigned_events = 0
    segments = []
    for index, interval in enumerate(normalized_intervals):
        start_time_ms = interval["start_time_ms"]
        end_time_ms = interval["end_time_ms"]
        interval_events = []
        for event in events:
            position = event.get("position_ms", event.get("position"))
            if position is None:
                raise ValueError(
                    f"Interval-aware localization event in "
                    f"{record.get('id', source_path)!r} has no position_ms."
                )
            position_ms = int(position)
            if start_time_ms <= position_ms < end_time_ms:
                shifted = copy.deepcopy(event)
                shifted["position_ms"] = position_ms - start_time_ms
                if "position" in shifted:
                    shifted["position"] = position_ms - start_time_ms
                interval_events.append(shifted)
                assigned_events += 1

        period = interval["period"]
        logical_path = _interval_logical_path(source_path, period, index)
        segments.append(
            {
                "id": f"{record.get('id', source_path)}::{period}",
                "logical_path": logical_path,
                "source_path": source_path,
                "start_time_ms": start_time_ms,
                "end_time_ms": end_time_ms,
                "period": period,
                "annotation_status": status,
                "events": interval_events,
            }
        )

    if assigned_events != len(events):
        raise ValueError(
            f"{len(events) - assigned_events} event(s) in "
            f"{record.get('id', source_path)!r} fall outside its declared "
            "half-open intervals."
        )
    return segments

def load_annotations(
    annotations_path,
    task_key=None,
    exclude_labels=None,
    multiview=False,
    input_type="video",
    allow_missing_labels=False,
    max_games=None
):

    with open(annotations_path, "r") as f:
        data = json.load(f)

    if not isinstance(data["data"], list):
        raise TypeError("OSL data must be a list")
    task_key = select_annotation_head(data, task_key)

    # this is used for data slicing experiments.
    # and doesn't affect the validation and test sets.
    # if you haven't added "data_scaling" to the config, this will be ignored.
    if max_games is not None:
        all_game_ids = sorted(set(
            item.get("metadata", {}).get("game_id", "")
            for item in data["data"]
        )) 

        # remove empty string if any items lack game_id
        all_game_ids = [g for g in all_game_ids if g]

        # warn if any items lack game_id
        items_without_game_id = sum(
            1 for item in data["data"]
            if not item.get("metadata", {}).get("game_id", "")
        )
        if items_without_game_id > 0:
            print(f"warning: {items_without_game_id}/{len(data['data'])} items have "
                  f"no game_id, these will not be affected by data slicing")

        if max_games < len(all_game_ids):
            keep_ids = set(all_game_ids[:max_games])
            original_count = len(data["data"])
            data["data"] = [
                item for item in data["data"]
                if item.get("metadata", {}).get("game_id", "") in keep_ids
            ]
            print(f"data slicing: {max_games}/{len(all_game_ids)} games, "
                  f"{len(data['data'])}/{original_count} samples retained")
    # ----- data slicing ends here -----

    exclude_labels = set(exclude_labels or [""])

    # Label list for the selected task
    label_list = [
        lbl for lbl in data["labels"][task_key]["labels"]
        if lbl not in exclude_labels
    ]
    label_map = {name: idx for idx, name in enumerate(label_list)}

    # Group by action id (without view suffix)
    grouped = defaultdict(lambda: {
        "video_paths": [],
        "label": None,
        "inputs": [],
    })

    for item in data["data"]:
        label_idx = None

        if "labels" in item and task_key in item["labels"]:
            action_label = item["labels"][task_key].get("label", None)
            if action_label in exclude_labels:
                continue

            if action_label in label_map:
                label_idx = label_map[action_label]

        elif not allow_missing_labels:
            # training mode requires labels
            continue

        # Extract group key
        item_id = item["id"]
        if multiview and "_view" in item_id:
            group_id = item_id.rsplit("_view", 1)[0]
        else:
            group_id = item_id

        # Collect clips
        clips = [
            inp["path"]
            for inp in item.get("inputs", [])
            if inp.get("type") == input_type and "path" in inp
        ]
        if not clips:
            continue

        grouped[group_id]["video_paths"].extend(clips)
        grouped[group_id]["inputs"].extend(
            dict(inp) for inp in item.get("inputs", [])
            if inp.get("type") == input_type and "path" in inp
        )
        if label_idx is not None:
            grouped[group_id]["label"] = label_idx
        grouped[group_id]["id"] = group_id
        grouped[group_id].setdefault("metadata", dict(item.get("metadata", {}) or {}))

    return list(grouped.values()), label_map


def load_annotations_(annotations_path, exclude_labels=None):
    with open(annotations_path, "r") as f:
        data = json.load(f)

    exclude_labels = exclude_labels or ["", "Challenge"]
    # Filter labels
    label_list = [
        name for name in data["labels"]["foul_type"]["labels"]
        if name not in exclude_labels
    ]
    
    label_map = {name: idx for idx, name in enumerate(label_list)}
    samples = []

    for item in data["data"]:
        foul_label = item["labels"]["foul_type"]["label"]
        
        # Skip unwanted labels
        if foul_label in exclude_labels:
            continue

        label_idx = label_map.get(foul_label, -1)
        if label_idx == -1:
            continue

        # collect *all* video clips
        all_clips = [
            c.get("path", "") for c in item.get("inputs", [])
            if c.get("type") == "video"
        ]
        all_clips = [p.replace("Dataset/Train", "train")
                     .replace("Dataset/Test", "test")
                     .replace("Dataset/Valid", "valid") + ".mp4"
                     for p in all_clips if p]

        if not all_clips:
            continue

        samples.append({
            "video_paths": all_clips,
            "label": label_idx
        })
    print(label_map)
    return samples, label_map


def has_localization_events(annotation_path):
    import json

    if annotation_path is None:
        return False

    with open(annotation_path) as f:
        data = json.load(f)

    for item in data.get("data", []):
        if item.get("events"):
            return True

    return False

def annotationstoe2eformat(
    label_files,
    video_dirs,
    input_fps,
    extract_fps,
    dali
):
    """
    Adapt SN Ball Action Spotting annotations to E2E format.

    Supports JSON with:
      - top-level "data"
      - video path in inputs[0]["path"]
      - events with "label" and "position_ms"

    Args:
        label_files (str | list[str]): Annotation JSON files
        video_dirs (str | list[str]): Root video directories
        input_fps (int): FPS expected by the model
        extract_fps (int): FPS for frame extraction
        dali (bool): Whether using DALI or OpenCV
    """

    if not isinstance(label_files, list):
        label_files = [label_files]
    if not isinstance(video_dirs, list):
        video_dirs = [video_dirs]

    assert len(label_files) == len(video_dirs)

    labels_e2e = []
    classes_by_label_dir = []
    task_name_list = []

    for label_path, video_dir in zip(label_files, video_dirs):
        logging.info(f"Processing {label_path} to e2e format")

        annotations = load_json(label_path)

        # ---- Extract class list (ball_action) ----
        for task_name, task_data in annotations["labels"].items():
            labels = task_data.get("labels", {})
            task_name_list.append(task_name)

        classes_by_label_dir.append(labels)

        video_properties = {}
        for video in tqdm.tqdm(annotations["data"]):
            for segment in expand_localization_intervals(video):
                video_path = segment["source_path"]
                full_video_path = os.path.join(video_dir, video_path)
                assert os.path.isfile(full_video_path), full_video_path

                if full_video_path not in video_properties:
                    vc = cv2.VideoCapture(full_video_path)
                    try:
                        if not vc.isOpened():
                            raise ValueError(
                                f"OpenCV cannot open video: {full_video_path}"
                            )
                        properties = {
                            "width": int(vc.get(cv2.CAP_PROP_FRAME_WIDTH)),
                            "height": int(vc.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                            "fps": float(vc.get(cv2.CAP_PROP_FPS)),
                            "num_frames": int(vc.get(cv2.CAP_PROP_FRAME_COUNT)),
                        }
                    finally:
                        vc.release()
                    if properties["fps"] <= 0 or properties["num_frames"] <= 0:
                        raise ValueError(
                            f"Invalid video metadata for {full_video_path}: "
                            f"fps={properties['fps']}, "
                            f"frames={properties['num_frames']}"
                        )
                    video_properties[full_video_path] = properties

                properties = video_properties[full_video_path]
                width = properties["width"]
                height = properties["height"]
                fps = properties["fps"]
                physical_num_frames = properties["num_frames"]
                target_fps = extract_fps if extract_fps < fps else fps
                sample_fps = read_fps(fps, target_fps)

                bounded = segment["end_time_ms"] is not None
                if bounded and dali:
                    raise ValueError(
                        "Interval-aware localization loading currently requires "
                        "the OpenCV backend; DALI cannot seek logical intervals."
                    )
                if bounded:
                    duration_ms = physical_num_frames / fps * 1000.0
                    if segment["end_time_ms"] > duration_ms + 1.0:
                        raise ValueError(
                            f"Interval end {segment['end_time_ms']} exceeds video "
                            f"duration {duration_ms:.3f} ms for {full_video_path}."
                        )
                    source_start_frame = int(
                        math.ceil(segment["start_time_ms"] * fps / 1000.0 - 1e-9)
                    )
                    source_end_frame = int(
                        math.ceil(segment["end_time_ms"] * fps / 1000.0 - 1e-9)
                    )
                    source_start_frame = max(
                        0, min(source_start_frame, physical_num_frames)
                    )
                    source_end_frame = max(
                        source_start_frame,
                        min(source_end_frame, physical_num_frames),
                    )
                    if source_end_frame <= source_start_frame:
                        raise ValueError(
                            f"Empty interval {segment['logical_path']!r}: "
                            f"[{segment['start_time_ms']}, "
                            f"{segment['end_time_ms']})"
                        )
                    segment_num_frames = source_end_frame - source_start_frame
                else:
                    source_start_frame = None
                    source_end_frame = None
                    segment_num_frames = physical_num_frames
                    metadata = video.get("metadata", {})
                    if metadata.get("frame_count_policy") == "available":
                        reference = metadata.get("reference_num_frames")
                        decoded = metadata.get("decoded_num_frames")
                        effective = metadata.get("num_frames")
                        if (not isinstance(reference, int) or reference <= 0
                                or not isinstance(decoded, int) or decoded <= 0
                                or effective != min(reference, decoded)
                                or effective > physical_num_frames):
                            raise ValueError(f"Invalid available frame window for {full_video_path}")
                        if dali:
                            raise ValueError("Available frame windows require the OpenCV backend")
                        source_start_frame, source_end_frame = 0, effective
                        segment_num_frames = effective

                num_frames_after = get_num_frames(
                    segment_num_frames, fps, target_fps
                )
                if dali:
                    if get_stride(fps, target_fps) != get_stride(
                        input_fps, extract_fps
                    ):
                        sample_fps = fps / get_stride(input_fps, extract_fps)
                        num_frames_dali = math.ceil(
                            segment_num_frames
                            / get_stride(input_fps, extract_fps)
                        )
                    else:
                        num_frames_dali = num_frames_after

                events = []
                for annotation in segment["events"]:
                    position_ms = float(annotation["position_ms"])
                    if dali and get_stride(fps, target_fps) != get_stride(
                        input_fps, extract_fps
                    ):
                        adj_frame = position_ms / 1000 * (
                            fps / get_stride(input_fps, extract_fps)
                        )
                    else:
                        adj_frame = position_ms / 1000 * sample_fps
                    if extract_fps <= 0:
                        if "frame" not in annotation:
                            raise ValueError("Native-frame annotations require an explicit frame index")
                        adj_frame = annotation.get("source_frame", annotation["frame"])
                        if bounded:
                            adj_frame -= source_start_frame
                    elif int(adj_frame) == 0:
                        adj_frame = 1
                    events.append(
                        {"frame": int(adj_frame), "label": annotation["label"]}
                    )
                events.sort(key=lambda item: item["frame"])

                labels_e2e.append(
                    {
                        "events": events,
                        "fps": sample_fps,
                        "num_frames": (
                            num_frames_dali if dali else num_frames_after
                        ),
                        "num_frames_base": segment_num_frames,
                        "num_events": len(events),
                        "width": width,
                        "height": height,
                        "video": full_video_path,
                        "path": segment["logical_path"],
                        "source_start_frame": source_start_frame,
                        "source_end_frame": source_end_frame,
                        "start_time_ms": segment["start_time_ms"],
                        "end_time_ms": segment["end_time_ms"],
                        "period": segment["period"],
                        "annotation_status": segment["annotation_status"],
                    }
                )

    # ---- Sanity checks ----
    base_classes = classes_by_label_dir[0]
    for c in classes_by_label_dir:
        assert c == base_classes

    labels_e2e.sort(
        key=lambda item: (item["video"], item.get("start_time_ms", 0))
    )

    return labels_e2e, task_name_list[0]


def annotationstoe2eformat_tracking(label_files, video_dirs, extract_fps, input_type="tracking_parquet", annotation_head=None):
    """
    Adapt tracking-parquet action-spotting annotations to E2E format.

    Mirrors annotationstoe2eformat's output schema, but reads a whole-match
    tracking parquet (via the per-game cache built by
    opensportslib.datasets.utils.tracking.load_or_build_game_cache) instead
    of a video file. Each event's position_ms is mapped to a native frame
    index via a searchsorted lookup on the cached videoTimeMs column (the
    absolute match clock, which lines up directly with position_ms) rather
    than the from-scratch fps computation the video path uses, then
    converted to a decimated (extract_fps) frame index the same way
    FrameReader converts native video frames.

    Args:
        label_files (str | list[str]): Annotation JSON files.
        video_dirs (str | list[str]): Root directories containing the
            tracking parquets referenced by each annotation file.
        extract_fps (float): Target fps to decimate the native tracking
            stream to. A non-positive value keeps every native frame.

    Returns:
        (labels_e2e, task_name): labels_e2e is a list of dicts with the
        same keys as annotationstoe2eformat's output (events/fps/
        num_frames/num_frames_base/video/path/num_events), plus a
        "stride" field (native rows per decimated frame) that dataset
        classes use to slice windows out of the cached native features.
    """
    from opensportslib.datasets.utils.tracking import load_or_build_game_cache
    from opensportslib.tracking.tracab import parse_utc

    if not isinstance(label_files, list):
        label_files = [label_files]
    if not isinstance(video_dirs, list):
        video_dirs = [video_dirs]
    assert len(label_files) == len(video_dirs)

    labels_e2e = []
    classes_by_label_dir = []
    task_name_list = []

    for label_path, video_dir in zip(label_files, video_dirs):
        logging.info(f"Processing {label_path} to e2e format (tracking)")

        annotations = load_json(label_path)

        task_name = select_annotation_head(annotations, annotation_head)
        labels = annotations["labels"][task_name].get("labels", {})
        task_name_list.append(task_name)
        classes_by_label_dir.append(labels)

        videos = annotations["data"]

        for video in tqdm.tqdm(videos):
            candidates = [i for i in video["inputs"] if i.get("type") == input_type]
            if len(candidates) != 1:
                raise ValueError(f"Expected one {input_type} input for {video.get('id')!r}; found {len(candidates)}")
            video_input = dict(candidates[0])
            for key in ("metadata_path", "tf05_path", "tf08_path"):
                if video_input.get(key):
                    video_input[key] = os.path.abspath(os.path.join(video_dir, video_input[key]))
            video_path = video_input["path"]
            full_video_path = os.path.join(video_dir, video_path)
            assert os.path.isfile(full_video_path), full_video_path

            _, times, _ = load_or_build_game_cache(full_video_path, descriptor=video_input)
            num_frames = len(times)

            native_fps = video_input.get("fps")
            if not native_fps:
                native_fps = 1000.0 / float(np.median(np.diff(times)))

            target_fps = (
                extract_fps if (extract_fps and extract_fps < native_fps) else native_fps
            )
            sample_fps = read_fps(native_fps, target_fps)
            stride = get_stride(native_fps, target_fps)
            num_frames_after = get_num_frames(num_frames, native_fps, target_fps)

            events = []
            for ann in video.get("events", []):
                if ann.get("head", task_name) != task_name:
                    continue
                if ann["label"] not in labels:
                    raise ValueError(f"Event label {ann['label']!r} absent from head {task_name!r}")
                if ann.get("timestamp_utc"):
                    if not video_input.get("UTC_time_start"):
                        raise ValueError("UTC events require input.UTC_time_start")
                    position_ms = (parse_utc(ann["timestamp_utc"]) - parse_utc(video_input["UTC_time_start"])).total_seconds() * 1000
                else:
                    position_ms = float(ann["position_ms"])
                if position_ms < 0 or (video_input.get("duration_ms") and position_ms >= video_input["duration_ms"]):
                    raise ValueError(f"Event timestamp {position_ms} outside tracking timeline")
                native_idx = int(np.searchsorted(times, position_ms))
                native_idx = min(max(native_idx, 0), num_frames - 1)
                adj_frame = native_idx // stride

                if adj_frame == 0:
                    adj_frame = 1

                events.append({
                    # Row-based index: what the training window slicer and
                    # get_labels() address the cached features by.
                    "frame": int(adj_frame),
                    # Clock-based index, matching what process_frame_predictions
                    # emits for this modality. The two differ because parquet
                    # rows do not advance at a fixed rate (see "frame_times"
                    # below), so frame-vs-frame metrics must use this one.
                    "eval_frame": int(sample_fps * (position_ms / 1000)),
                    "label": ann["label"],
                })

            events.sort(key=lambda x: x["frame"])

            labels_e2e.append({
                "input": dict(video_input),
                "events": events,
                "fps": sample_fps,
                "num_frames": num_frames_after,
                "num_frames_base": num_frames,
                "num_events": len(events),
                "video": full_video_path,
                "path": video_path,
                "stride": stride,
                # Absolute match clock (videoTimeMs) of each decimated frame.
                # A tracking parquet's row 0 is NOT t=0 (recording starts
                # mid-broadcast) and the clock jumps across half-time, so a
                # frame index cannot be turned back into a timestamp by
                # dividing by fps. Predictions must be reported on this clock
                # to line up with the annotations' position_ms.
                "frame_times": times[::stride].astype(np.float64, copy=True),
            })

    base_classes = classes_by_label_dir[0]
    for c in classes_by_label_dir:
        assert c == base_classes

    labels_e2e.sort(key=lambda x: x["video"])

    return labels_e2e, task_name_list[0]


# def annotationstoe2eformat(label_files, video_dirs, input_fps, extract_fps, dali):
#     """Adapt annotations jsons to e2e format.

#     Args:
#         label_files (string,list[string]): Json files of annotations.
#         label_dirs (string,list[string]): Data root folder of videos. Must match number of label files.
#         input_fps (int): Fps of input videos.
#         extract_fps (int): Fps at which we extract frames.
#         dali (bool): WHether processing with dali or opencv.
#     """

#     if not isinstance(label_files, list):
#         label_files = [label_files]
#     if not isinstance(video_dirs, list):
#         video_dirs = [video_dirs]
#     assert len(label_files) == len(video_dirs)

#     labels_e2e = list()
#     classes_by_label_dir = []
#     for label_dir, video_dir in zip(label_files, video_dirs):
#         logging.info("Processing " + label_dir + " to e2e format.")
#         videos = []
#         annotations = load_json(label_dir)
#         labels = annotations["labels"]
#         classes_by_label_dir.append(labels)
#         videos = annotations["videos"]
#         for video in tqdm.tqdm(videos):
#             if "annotations" in video.keys():
#                 video_annotations = video["annotations"]
#             else:
#                 video_annotations = []

#             num_events = 0

#             vc = cv2.VideoCapture(os.path.join(video_dir, video["path"]))
#             width = int(vc.get(cv2.CAP_PROP_FRAME_WIDTH))
#             height = int(vc.get(cv2.CAP_PROP_FRAME_HEIGHT))
#             fps = vc.get(cv2.CAP_PROP_FPS)
#             num_frames = int(vc.get(cv2.CAP_PROP_FRAME_COUNT))

#             sample_fps = read_fps(fps, extract_fps if extract_fps < fps else fps)
#             num_frames_after = get_num_frames(
#                 num_frames, fps, extract_fps if extract_fps < fps else fps
#             )

#             if dali:
#                 if get_stride(
#                     fps, extract_fps if extract_fps < fps else fps
#                 ) != get_stride(input_fps, extract_fps):
#                     sample_fps = fps / get_stride(input_fps, extract_fps)
#                     num_frames_dali = math.ceil(
#                         num_frames / get_stride(input_fps, extract_fps)
#                     )
#                 else:
#                     num_frames_dali = num_frames_after

#             # video_id = os.path.splitext(video["path"])[0]
#             video_id = os.path.join(video_dir, video["path"])

#             events = []
#             for annotation in video_annotations:
#                 if dali:
#                     if get_stride(
#                         fps, extract_fps if extract_fps < fps else fps
#                     ) != get_stride(input_fps, extract_fps):
#                         adj_frame = (
#                             float(annotation["position"])
#                             / 1000
#                             * (fps / get_stride(input_fps, extract_fps))
#                         )
#                     else:
#                         adj_frame = float(annotation["position"]) / 1000 * sample_fps
#                     if int(adj_frame) == 0:
#                         adj_frame = 1
#                 else:
#                     adj_frame = float(annotation["position"]) / 1000 * sample_fps
#                 events.append(
#                     {
#                         "frame": int(adj_frame),
#                         "label": annotation["label"],
#                         "team": annotation["team"],
#                         "visibility": annotation["visibility"],
#                     }
#                 )

#             num_events += len(events)
#             events.sort(key=lambda x: x["frame"])

#             labels_e2e.append(
#                 {
#                     "events": events,
#                     "fps": sample_fps,
#                     "num_frames": num_frames_dali if dali else num_frames_after,
#                     "num_frames_base": num_frames,
#                     "num_events": len(events),
#                     "width": width,
#                     "height": height,
#                     "video": video_id,
#                     "path": video["path"],
#                 }
#             )
#         assert len(video_annotations) == num_events
#     classes = classes_by_label_dir[0]
#     for classes_tmp in classes_by_label_dir:
#         assert classes == classes_tmp
#     labels_e2e.sort(key=lambda x: x["video"])
#     return labels_e2e

def construct_labels(path, extract_fps):
    """This method is used when the input of the dataset is a video file instead of a json file.
    It creates a pseudo json by processing the video to get metadatas.

    Args:
        path (string): The path of the video file.
        extract_fps (int): The fps at which we want to extract frames.

    Returns:
        List(dict): The pseudo json object.
        (int): stride at which we will process the video.
    """
    wanted_sample_fps = extract_fps
    vc = cv2.VideoCapture(path)
    fps = vc.get(cv2.CAP_PROP_FPS)
    num_frames = int(vc.get(cv2.CAP_PROP_FRAME_COUNT))

    sample_fps = read_fps(fps, wanted_sample_fps if wanted_sample_fps < fps else fps)
    num_frames_after = get_num_frames(
        num_frames, fps, wanted_sample_fps if wanted_sample_fps < fps else fps
    )

    return [
        {
            "video": path,
            "path": path,
            "num_frames": num_frames_after,
            "num_frames_base": num_frames,
            "num_events": 0,
            "events": [],
            "fps": sample_fps,
            "width": 398,
            "height": 224,
        }
    ], get_stride(fps, wanted_sample_fps if wanted_sample_fps < fps else fps)


# def get_repartition_gpu():
#     """Returns the distribution of gpus that will be used by pipelines for dali."""
#     x = torch.cuda.device_count() - 1
#     print("Number of gpus:", x)
#     if x == 1:
#         return [0], [0]
#     if x == 2:
#         return [0, 1], [0, 1]
#     elif x == 3:
#         return [0, 1], [1, 2]
#     elif x > 3:
#         return [0, 1, 2, 3], [0, 2, 1, 3]

def get_repartition_gpu(max_train_gpus=2):
    n = torch.cuda.device_count()

    if n == 0:
        return [], []

    train_gpus = list(range(min(n, max_train_gpus)))
    dali_gpus = train_gpus.copy()

    return train_gpus, dali_gpus
    

def check_config(cfg, split="train"):
    """Check for incoherences, missing elements in dict config.
    The checks are different regarding the methods.

    Args:
        cfg (dict): Config dictionnary.

    """
    from opensportslib.core.config.accessors import (
        get_component_name_by_kind,
        get_input_cfg,
        get_data_modality,
        get_data_params,
        get_loader_backend,
        get_runner_type,
        get_split_annotation_path,
        get_train_epochs,
    )
    from opensportslib.core.utils.config import load_json, load_classes
    from omegaconf import ListConfig
    if get_runner_type(cfg) == "runner_e2e":
        if get_loader_backend(cfg) == "dali":
            cfg.TRAIN.execution.repartitions = get_repartition_gpu(cfg.SYSTEM.gpu.count)
        primary_modality = get_data_modality(cfg)
        assert primary_modality in ["rgb", "video", "tracking_parquet", "tracking_tracab"]
        backbone_type = get_component_name_by_kind(cfg, "encoder")
        assert backbone_type in [
            # From torchvision
            "rn18",
            "rn18_tsm",
            "rn18_gsm",
            "rn50",
            "rn50_tsm",
            "rn50_gsm",
            # From timm (following its naming conventions)
            "rny002",
            "rny002_tsm",
            "rny002_gsm",
            "rny008",
            "rny008_tsm",
            "rny008_gsm",
            # tracking graph encoder, sequence output (see models/backbones/builder.py)
            "graph_conv_seq",
            # From timm
            "convnextt",
            "convnextt_tsm",
            "convnextt_gsm",
        ]
        head_type = get_component_name_by_kind(cfg, "head")
        assert head_type in ["", "gru", "deeper_gru", "mstcn", "asformer"]
        train_bs = cfg.DATA.common.splits.train.dataloader.batch_size
        acc_grad_iter = cfg.TRAIN.execution.acc_grad_iter
        if acc_grad_iter < 1:
            raise ValueError("TRAIN.execution.acc_grad_iter must be at least 1")
        # DALI divides its configured batch into accumulation microbatches.
        # OpenCV accumulates gradients across independent DataLoader batches.
        if get_loader_backend(cfg) == "dali" and train_bs % acc_grad_iter != 0:
            raise ValueError(
                "DALI train batch_size must be divisible by TRAIN.execution.acc_grad_iter"
            )
        assert cfg.TRAIN.execution.criterion_valid in ["map", "loss"]
        assert get_train_epochs(cfg) == cfg.TRAIN.scheduler.num_epochs
        assert cfg.TRAIN.execution.acc_grad_iter == cfg.TRAIN.scheduler.acc_grad_iter

        if split=="train":
            data_path = get_split_annotation_path(cfg, "train")
        elif split=="valid":
            data_path = get_split_annotation_path(cfg, "valid")
        elif split=="test":
            data_path = get_split_annotation_path(cfg, "test")
        else:
            raise ValueError(f"Unknown split {split}")
        
        if cfg.TRAIN.execution.start_valid_epoch is None:
            cfg.TRAIN.execution.start_valid_epoch = (
                get_train_epochs(cfg) - cfg.TRAIN.execution.base_num_valid_epochs
            )
        data_params = get_data_params(cfg)
        crop_dim = data_params.get("crop_dim")
        if crop_dim is None or crop_dim <= 0:
            input_cfg = get_input_cfg(cfg)
            params = input_cfg.get("params")
            if isinstance(params, dict):
                params["crop_dim"] = None
        if (
            data_path != None
            and os.path.isfile(data_path)
            and data_path.endswith(".json")
            and "labels" in load_json(data_path).keys()
        ):
            document = load_json(data_path)
            if primary_modality in {"tracking_parquet", "tracking_tracab"}:
                head = select_annotation_head(document, get_data_params(cfg).get("annotation_head"))
                classes = document["labels"][head].get("labels", {})
            else:
                for task_data in document["labels"].values():
                    classes = task_data.get("labels", {})
        else:
            assert isinstance(cfg.DATA.common.classes, (list, ListConfig))
            classes = cfg.DATA.common.classes
        
        #print(classes)
        cfg.DATA.common.classes = load_classes(classes)


def whether_infer_split(cfg):
    """Given a config dict, check whether we want to infer a split or a single element (can be a game, video or feature file)/

    Args:
        cfg (dict): Config dict.

    Returns:
        bool : True if we infer split, false otherwise. Raises an error if the input is not expected.
    """
    split_type = getattr(cfg, "type", None)
    split_name = getattr(cfg, "split", None)
    annotation_path = getattr(cfg, "annotation_path", getattr(cfg, "path", None))

    if split_type == "SoccerNetGames" or split_type == "SoccerNetClipsTestingCALF":
        if split_name is None:
            return False
        else:
            return True
    elif (
        split_type == "FeatureVideosfromJSON" or split_type == "FeatureVideosChunksfromJson"
    ):
        if annotation_path and annotation_path.endswith(".json"):
            return True
        else:
            return False
    elif split_type in (
        "VideoGameWithOpencvVideo",
        "VideoGameWithDaliVideo",
        "TrackingActionSpotVideo",
    ):
        if annotation_path and annotation_path.endswith(".json"):
            return True
        else:
            return False
    elif split_type == "H5OSLJsonSpotting":
        return bool(annotation_path and annotation_path.endswith(".json"))
    else:
        raise ValueError(f"Unknown dataset type {split_type}")
