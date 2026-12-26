"""Pothole-only CCTV inference pipeline.

Responsibilities:
1. Read a configured recorded CCTV/video source.
2. Run the pothole YOLO model.
3. Apply temporal validation from core.temporal_validator_revised.
4. Emit newly confirmed pothole events to main.py.
5. Preserve image-space provenance (source, frame, bbox and centroid).

No streetlight, pole, PPE, GPS, or dashboard functionality is included.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Tuple

import cv2
import yaml

from .model_manager import ModelManager
from .spatial_mapper import SpatialMapper
from core.temporal_validator_revised import (
    LifecycleState,
    TemporalValidator,
)

logger = logging.getLogger("Pothole.InferencePipeline")


class InferencePipeline:
    """Run pothole inference and emit temporally confirmed events."""

    def __init__(self, config_path: str = "app_config.yaml") -> None:
        self.project_root = Path(__file__).resolve().parent.parent
        self.config_path = self._resolve_path(config_path)
        self.config = self._load_config(self.config_path)

        runtime = self.config.get("runtime", {}) or {}
        self.test_mode = bool(runtime.get("TEST_MODE", True))
        self.frame_skip = max(1, int(runtime.get("FRAME_SKIP", 2)))
        self.resize_width = max(1, int(runtime.get("RESIZE_WIDTH", 640)))
        self.debug_overlay = bool(runtime.get("DEBUG_OVERLAY", True))
        self.export_frames = bool(runtime.get("EXPORT_FRAMES", False))
        self.max_export_frames = max(0, int(runtime.get("MAX_EXPORT_FRAMES", 20)))
        self.loop_test_video = bool(runtime.get("LOOP_TEST_VIDEO", False))

        self.video_sources = self.config.get("video_sources", {}) or {}
        self.confidence_thresholds = self.config.get(
            "confidence_thresholds", {}
        ) or {}

        # The current model manager loads models from the project models/ folder.
        self.model_manager = ModelManager(test_mode=self.test_mode)
        self.temporal_validator = TemporalValidator(
            persistence_rules={"pothole": 5},
            iou_threshold=0.40,
            max_misses=2,
        )
        self.spatial_mapper = SpatialMapper()

        self.is_running = False
        self._exported_frames = 0
        self._run_id = None
        self._export_dir = self.project_root / "thesis_exports"

    def _resolve_path(self, path: str | Path) -> Path:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = self.project_root / candidate
        return candidate.resolve()

    @staticmethod
    def _load_config(path: Path) -> dict:
        try:
            with path.open("r", encoding="utf-8") as file:
                loaded = yaml.safe_load(file)
            if not isinstance(loaded, dict):
                raise ValueError("Configuration root must be a YAML mapping.")
            return loaded
        except (OSError, yaml.YAMLError, ValueError) as exc:
            raise RuntimeError(f"Could not load app configuration '{path}': {exc}") from exc

    def _resolve_video_source(self, pipeline_type: str) -> Path:
        if pipeline_type != "pothole":
            raise ValueError(
                f"Unsupported pipeline '{pipeline_type}'. This project is pothole-only."
            )

        source = self.video_sources.get("pothole_test")
        if not source:
            raise RuntimeError(
                "Missing 'video_sources.pothole_test' in app_config.yaml."
            )

        source_path = self._resolve_path(str(source))
        if not source_path.is_file():
            raise FileNotFoundError(
                f"Configured pothole video was not found: {source_path}"
            )
        return source_path

    def start_pipeline(
        self, pipeline_type: str
    ) -> Generator[Tuple[bool, Any, List[dict]], None, None]:
        """Yield (success, annotated_frame, newly_confirmed_events) per frame."""
        if pipeline_type != "pothole":
            raise ValueError(
                f"Unsupported pipeline '{pipeline_type}'. Only 'pothole' is available."
            )
        if self.is_running:
            logger.warning("Inference pipeline is already running.")
            return

        source_path = self._resolve_video_source(pipeline_type)
        self.is_running = True
        self._exported_frames = 0
        self._run_id = int(time.time())
        self.temporal_validator.reset()

        capture = None
        model_loaded = False
        processed_frame_index = 0

        try:
            logger.info("Opening pothole video source: %s", source_path)
            self.model_manager.load_pipeline("pothole")
            model_loaded = True

            capture = cv2.VideoCapture(str(source_path))
            if not capture.isOpened():
                raise RuntimeError(f"OpenCV could not open video: {source_path}")

            while self.is_running:
                ret, original_frame = capture.read()

                if not ret:
                    if self.loop_test_video and self.test_mode:
                        logger.info(
                            "Configured test-video loop enabled; restarting video "
                            "and clearing temporal tracks."
                        )
                        # The end and beginning of a looped video are not
                        # temporally continuous observations. Prevent a track
                        # from the previous pass from matching the next pass.
                        self.temporal_validator.reset()
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break

                source_frame_index = int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                if source_frame_index < 0:
                    source_frame_index = processed_frame_index

                processed_frame_index += 1

                if self.test_mode and (processed_frame_index - 1) % self.frame_skip != 0:
                    continue

                frame = original_frame
                if self.test_mode:
                    height, width = frame.shape[:2]
                    if width > self.resize_width:
                        scale = self.resize_width / float(width)
                        frame = cv2.resize(
                            frame,
                            (self.resize_width, max(1, int(height * scale))),
                            interpolation=cv2.INTER_AREA,
                        )

                events, detections, confirmed_tracks = self._process_frame(
                    frame=frame,
                    source_id=source_path.name,
                    source_frame_index=source_frame_index,
                )

                annotated_frame = self._draw_debug_overlay(
                    frame, detections, confirmed_tracks
                )

                if (
                    self.export_frames
                    and self._exported_frames < self.max_export_frames
                    and detections
                ):
                    self._export_dir.mkdir(parents=True, exist_ok=True)
                    export_path = self._export_dir / (
                        f"pothole_{self._run_id}_frame_{source_frame_index}.jpg"
                    )
                    if cv2.imwrite(str(export_path), annotated_frame):
                        self._exported_frames += 1
                        logger.info("Saved annotated frame: %s", export_path)

                # IMPORTANT: yield confirmed events, not raw detections.
                yield True, annotated_frame, events

                if self.test_mode:
                    time.sleep(0.005)

            logger.info(
                "Pothole video processing completed. Source=%s processed_frames=%s",
                source_path.name,
                processed_frame_index,
            )

        finally:
            self.is_running = False
            if capture is not None:
                capture.release()
            if model_loaded:
                self.model_manager.unload_all()
            logger.info("Pothole inference resources released.")

    def _process_frame(
        self,
        frame,
        source_id: str,
        source_frame_index: int,
    ) -> Tuple[List[dict], List[dict], list]:
        """Infer potholes, update temporal tracks, and create confirmed events."""
        current_detections: List[dict] = []

        for model_name, engine in self.model_manager.active_models.items():
            results = engine.predict(frame)

            for result in results:
                names = result.names
                for box in result.boxes:
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    class_name = names[class_id]
                    normalised_name = str(class_name).strip().lower()

                    # Ignore any non-pothole class if the checkpoint contains one.
                    if normalised_name != "pothole":
                        continue

                    threshold = float(
                        self.confidence_thresholds.get("pothole", 0.20)
                    )
                    if confidence < threshold:
                        continue

                    bbox = box.xyxy[0].tolist()
                    current_detections.append(
                        {
                            "class_name": "pothole",
                            "bbox": [float(value) for value in bbox],
                            "conf": confidence,
                        }
                    )

        # update() returns only tracks newly confirmed on this processed frame.
        newly_confirmed = self.temporal_validator.update(current_detections)
        active_confirmed = self.temporal_validator.get_active_confirmed_tracks()

        events: List[dict] = []
        for track in newly_confirmed:
            image_space = self.spatial_mapper.map_pothole_detection(
                bbox=track.bbox,
                source_id=source_id,
                frame_index=source_frame_index,
                frame_shape=frame.shape,
                track_id=track.obj_id,
            )
            events.append(
                {
                    "event_type": "ROAD_HAZARD_POTHOLE",
                    "class_name": "pothole",
                    "state": LifecycleState.CONFIRMED.value,
                    "track_id": track.obj_id,
                    "bbox": list(track.bbox),
                    "confidence": float(track.confidence or 0.0),
                    "source_frame_index": source_frame_index,
                    "processed_frame_index": self.temporal_validator.update_index,
                    "spatial_reference": "image_space",
                    "image_space": image_space,
                }
            )

        return events, current_detections, active_confirmed

    def _draw_debug_overlay(
        self,
        frame,
        current_detections: List[dict],
        confirmed_tracks: list,
    ):
        """Draw current detections and confirmed-track labels on a copy of frame."""
        if not self.debug_overlay:
            return frame

        annotated = frame.copy()

        for detection in current_detections:
            x1, y1, x2, y2 = map(int, detection["bbox"])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(
                annotated,
                f"Pothole {detection['conf']:.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 165, 255),
                2,
                cv2.LINE_AA,
            )

        for track in confirmed_tracks:
            x1, y1, x2, y2 = map(int, track.bbox)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                annotated,
                f"CONFIRMED #{track.obj_id}",
                (x1, min(annotated.shape[0] - 5, y2 + 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        return annotated

    def stop_pipeline(self) -> None:
        """Request a graceful stop of the active video-processing loop."""
        self.is_running = False
