"""Revised temporal validator for CCTV pothole detection.

Policy:
- A track is confirmed after five matched observations.
- Up to two consecutive processed-frame misses are tolerated.
- A miss does not erase previously accumulated matched observations.
- A confirmed track generates exactly one confirmation event.
- Tracks are retired after more than max_misses consecutive misses.

This module deliberately does not claim that a track is a unique physical pothole
across long occlusions or after track retirement.
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("CitySense.TemporalValidator")


class LifecycleState(Enum):
    DETECTED = "DETECTED"
    CONFIRMED = "CONFIRMED"
    MAINTENANCE_STARTED = "MAINTENANCE_STARTED"
    MAINTENANCE_DONE = "MAINTENANCE_DONE"


class TrackedObject:
    """A single temporally associated detection track."""

    def __init__(
        self,
        obj_id: int,
        class_name: str,
        bbox: Sequence[float],
        confidence: Optional[float] = None,
    ) -> None:
        self.obj_id = int(obj_id)
        self.class_name = str(class_name)
        self.bbox = [float(v) for v in bbox]
        self.confidence = None if confidence is None else float(confidence)

        # `hit_streak` is retained for compatibility with existing project code.
        # It represents accumulated matched observations, not necessarily
        # strictly consecutive observations.
        self.hit_streak = 1
        self.matched_observations = 1
        self.miss_streak = 0
        self.total_misses = 0
        self.age = 1
        self.state = LifecycleState.DETECTED
        self.confirmed_on_update: Optional[int] = None

    @property
    def is_confirmed(self) -> bool:
        return self.state in {
            LifecycleState.CONFIRMED,
            LifecycleState.MAINTENANCE_STARTED,
            LifecycleState.MAINTENANCE_DONE,
        }


class TemporalValidator:
    """IoU-based temporal association and one-time track confirmation."""

    def __init__(
        self,
        persistence_rules: Optional[Dict[str, int]] = None,
        iou_threshold: float = 0.40,
        max_misses: int = 2,
    ) -> None:
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1")
        if max_misses < 0:
            raise ValueError("max_misses cannot be negative")

        self.tracked_objects: Dict[int, TrackedObject] = {}
        self.next_obj_id = 1
        self.persistence_rules = dict(
            persistence_rules or {"pothole": 5, "light_off": 3}
        )
        self.iou_threshold = float(iou_threshold)
        self.max_misses = int(max_misses)
        self.update_index = 0

    @staticmethod
    def _valid_bbox(box: Sequence[float]) -> bool:
        if len(box) != 4:
            return False
        try:
            x1, y1, x2, y2 = (float(v) for v in box)
        except (TypeError, ValueError):
            return False
        return x2 > x1 and y2 > y1

    @staticmethod
    def _calculate_iou(
        box_a: Sequence[float], box_b: Sequence[float]
    ) -> float:
        ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
        bx1, by1, bx2, by2 = (float(v) for v in box_b)

        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - intersection
        return intersection / union if union > 0.0 else 0.0

    def reset(self) -> None:
        """Clear tracks between independent videos/sessions."""
        self.tracked_objects.clear()
        self.next_obj_id = 1
        self.update_index = 0

    def _normalise_detections(
        self, detections: Sequence[dict]
    ) -> List[dict]:
        normalised = []
        for index, det in enumerate(detections):
            if not isinstance(det, dict):
                logger.warning("Skipping malformed detection at index %s", index)
                continue
            class_name = det.get("class_name")
            bbox = det.get("bbox")
            if not class_name or not isinstance(bbox, (list, tuple)):
                logger.warning("Skipping detection missing class_name/bbox")
                continue
            if not self._valid_bbox(bbox):
                logger.warning("Skipping detection with invalid bbox: %r", bbox)
                continue
            try:
                confidence = det.get("conf")
                confidence = None if confidence is None else float(confidence)
            except (TypeError, ValueError):
                logger.warning("Skipping detection with invalid confidence")
                continue
            normalised.append({
                "class_name": str(class_name),
                "bbox": [float(v) for v in bbox],
                "conf": confidence,
                "_input_index": index,
            })
        return normalised

    def update(self, current_detections: Sequence[dict]) -> List[TrackedObject]:
        """Update tracks and return *newly confirmed* tracks only.

        Detection format:
            {"class_name": "pothole", "bbox": [x1, y1, x2, y2], "conf": 0.85}

        A track's confirmation is emitted once, on the update where its
        matched-observation count reaches the class persistence requirement.
        """
        self.update_index += 1
        detections = self._normalise_detections(current_detections or [])
        newly_confirmed: List[TrackedObject] = []

        # Build all eligible detection-track pairs, then greedily assign by
        # descending IoU. This avoids input-order-dependent matching.
        candidate_pairs: List[Tuple[float, int, int]] = []
        track_ids = sorted(self.tracked_objects)
        for det_index, det in enumerate(detections):
            for obj_id in track_ids:
                track = self.tracked_objects[obj_id]
                if track.class_name != det["class_name"]:
                    continue
                iou = self._calculate_iou(track.bbox, det["bbox"])
                if iou > self.iou_threshold:
                    candidate_pairs.append((iou, det_index, obj_id))

        candidate_pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
        assigned_detections = set()
        assigned_tracks = set()
        matches: List[Tuple[int, int]] = []
        for _iou, det_index, obj_id in candidate_pairs:
            if det_index in assigned_detections or obj_id in assigned_tracks:
                continue
            assigned_detections.add(det_index)
            assigned_tracks.add(obj_id)
            matches.append((det_index, obj_id))

        # Apply matched observations.
        for det_index, obj_id in matches:
            det = detections[det_index]
            track = self.tracked_objects[obj_id]
            track.bbox = det["bbox"]
            track.confidence = det["conf"]
            track.hit_streak += 1
            track.matched_observations += 1
            track.miss_streak = 0
            track.age += 1

        # Unmatched tracks accumulate consecutive misses and expire after the
        # configured tolerance. They do not emit repeat confirmation events.
        expired_ids = []
        for obj_id, track in list(self.tracked_objects.items()):
            if obj_id not in assigned_tracks:
                track.miss_streak += 1
                track.total_misses += 1
                track.age += 1
            if track.miss_streak > self.max_misses:
                expired_ids.append(obj_id)

        for obj_id in expired_ids:
            del self.tracked_objects[obj_id]

        # Start a new track for each unmatched valid detection.
        for det_index, det in enumerate(detections):
            if det_index in assigned_detections:
                continue
            track = TrackedObject(
                obj_id=self.next_obj_id,
                class_name=det["class_name"],
                bbox=det["bbox"],
                confidence=det["conf"],
            )
            self.tracked_objects[self.next_obj_id] = track
            self.next_obj_id += 1

        # Confirm only once. New tracks start with one matched observation.
        for track in self.tracked_objects.values():
            required_hits = int(self.persistence_rules.get(track.class_name, 1))
            if required_hits < 1:
                required_hits = 1
            if (
                track.state == LifecycleState.DETECTED
                and track.matched_observations >= required_hits
                and track.miss_streak == 0
            ):
                track.state = LifecycleState.CONFIRMED
                track.confirmed_on_update = self.update_index
                newly_confirmed.append(track)
                logger.info(
                    "Track confirmed: class=%s id=%s hits=%s update=%s",
                    track.class_name,
                    track.obj_id,
                    track.matched_observations,
                    self.update_index,
                )

        return newly_confirmed

    def get_active_confirmed_tracks(self) -> List[TrackedObject]:
        """Return currently active confirmed tracks for overlays/status views."""
        return [
            track
            for track in self.tracked_objects.values()
            if track.is_confirmed and track.miss_streak == 0
        ]

    def get_active_tracks(self) -> List[TrackedObject]:
        """Return all currently retained tracks, including tentative tracks."""
        return list(self.tracked_objects.values())
