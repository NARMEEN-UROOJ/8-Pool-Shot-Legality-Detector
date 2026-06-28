"""
Ball detection + tracking wrapper around Ultralytics YOLO.

Runs YOLO's built-in tracker (ByteTrack, shipped with ultralytics — no
separate DeepSORT integration needed) frame by frame and returns a clean,
pipeline-friendly representation of tracked balls.
"""
from dataclasses import dataclass
from typing import List, Tuple, Set
from collections import Counter

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class TrackedBall:
    track_id: int
    class_name: str
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    center: Tuple[float, float]              # (cx, cy)
    confidence: float
    frame_idx: int
    whiteness: float = 0.0  # 0-1, how visually white/bright this box's pixels are


def _compute_whiteness(frame, bbox) -> float:
    """
    Sanity-check signal independent of the YOLO class label: how white does
    this region actually look in the raw pixels? White = bright AND
    low-saturation (colored balls have high saturation even when glossy).
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w = frame.shape[:2]
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, w), min(y2, h)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mean_s = float(np.mean(hsv[:, :, 1]))
    mean_v = float(np.mean(hsv[:, :, 2]))
    return (mean_v / 255.0) * (1.0 - mean_s / 255.0)


class BallPerception:
    def __init__(self, model_path: str, tracker_cfg: str = "bytetrack.yaml", conf: float = 0.25):
        """
        model_path: path to a trained YOLO .pt checkpoint for pool balls.
        tracker_cfg: "bytetrack.yaml" or "botsort.yaml" (both ship with ultralytics).
        conf: detection confidence threshold. Lowered from 0.35 to 0.25 -
            fast-moving balls (right after a break/strike) get blurry and
            often fall just under a stricter threshold, which is exactly
            the moment we most need a detection.
        """
        self.model = YOLO(model_path)
        self.tracker_cfg = tracker_cfg
        self.conf = conf

    def track_video(self, video_path: str):
        """
        Generator that yields (frame_idx, frame_bgr, List[TrackedBall]) for every frame
        in the video, in order.
        """
        results_gen = self.model.track(
            source=video_path,
            tracker=self.tracker_cfg,
            conf=self.conf,
            stream=True,
            persist=True,
            verbose=False,
        )
        for frame_idx, result in enumerate(results_gen):
            frame = result.orig_img
            balls: List[TrackedBall] = []
            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                ids = result.boxes.id.cpu().numpy().astype(int)
                confs = result.boxes.conf.cpu().numpy()
                clss = result.boxes.cls.cpu().numpy().astype(int)
                names = result.names
                for box, tid, conf, cls in zip(boxes, ids, confs, clss):
                    x1, y1, x2, y2 = box
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    bbox = (float(x1), float(y1), float(x2), float(y2))
                    balls.append(
                        TrackedBall(
                            track_id=int(tid),
                            class_name=names[int(cls)],
                            bbox=bbox,
                            center=(float(cx), float(cy)),
                            confidence=float(conf),
                            frame_idx=frame_idx,
                            whiteness=_compute_whiteness(frame, bbox),
                        )
                    )
            yield frame_idx, frame, balls


def find_cue_track_ids(all_balls_by_frame: List[List["TrackedBall"]], cue_class_name: str,
                        min_class_votes: int = 3, whiteness_threshold: float = 0.75,
                        min_whiteness_appearances: int = 3) -> Set[int]:
    """
    Identify ALL track IDs that plausibly represent the cue ball at some
    point in the clip - not just one.

    Why a set, not a single ID: the cue ball's track can fragment into
    multiple IDs across a clip (motion blur during a fast strike causes a
    brief detection gap, and ByteTrack issues a new ID once it reappears).
    Picking a single "winner" ID risks excluding the exact moment a real
    collision happened, if that moment occurred under a different ID than
    the one ultimately chosen.

    A track qualifies if EITHER:
      - it was classified as `cue_class_name` at least `min_class_votes`
        times, OR
      - its pixels looked NEAR-PURE white (>= whiteness_threshold) in at
        least `min_whiteness_appearances` frames.

    whiteness_threshold is deliberately strict (0.75, near-pure white) -
    a looser bar catches mostly-white striped balls (common in standard
    ball sets, which are half white + a colored band) as false positives.
    This fallback exists for cases where the classifier itself fails
    (e.g. motion blur on real footage); on clean footage the classifier
    is usually reliable enough that this fallback should rarely fire.
    """
    class_votes: Counter = Counter()
    whiteness_high_count: Counter = Counter()
    appearances: Counter = Counter()

    for balls in all_balls_by_frame:
        for b in balls:
            appearances[b.track_id] += 1
            if b.class_name.lower() == cue_class_name.lower():
                class_votes[b.track_id] += 1
            if b.whiteness >= whiteness_threshold:
                whiteness_high_count[b.track_id] += 1

    candidates: Set[int] = set()
    for tid in appearances:
        if class_votes[tid] >= min_class_votes:
            candidates.add(tid)
        elif whiteness_high_count[tid] >= min_whiteness_appearances:
            candidates.add(tid)
    return candidates
