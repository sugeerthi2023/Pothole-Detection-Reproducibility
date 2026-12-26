"""Laptop CPU inference runtime for the CitySense YOLO pipeline.

This module exposes a small, explicit inference interface. Detection parameters
are configurable at construction time and can be supplied by ModelManager or
the application configuration.

Defaults preserve the pothole-paper inference setup:
    confidence threshold = 0.20
    NMS IoU threshold     = 0.70
    inference image size  = 640

The runtime returns Ultralytics Results objects as a list, so callers can safely
iterate over the results after prediction completes.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

from ultralytics import YOLO

logger = logging.getLogger("CitySense.LaptopRuntime")


class YOLOCPUInference:
    """Run an Ultralytics YOLO model on CPU for frame-by-frame inference."""

    def __init__(
        self,
        confidence: float = 0.20,
        iou: float = 0.70,
        image_size: int = 640,
        device: str = "cpu",
        max_det: int = 300,
    ) -> None:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if not 0.0 <= iou <= 1.0:
            raise ValueError("iou must be between 0 and 1")
        if image_size <= 0:
            raise ValueError("image_size must be a positive integer")
        if max_det <= 0:
            raise ValueError("max_det must be a positive integer")

        self.model: Optional[YOLO] = None
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.image_size = int(image_size)
        self.device = str(device)
        self.max_det = int(max_det)
        self.model_path: Optional[str] = None

    def load_model(self, model_path: str) -> "YOLOCPUInference":
        """Load the requested checkpoint and return this runtime instance."""
        if not model_path:
            raise ValueError("model_path must be provided")

        resolved_path = os.path.abspath(os.path.expanduser(model_path))
        if not os.path.isfile(resolved_path):
            logger.error("Model file not found: %s", resolved_path)
            raise FileNotFoundError(f"Missing model file: {resolved_path}")

        logger.info(
            "Loading YOLO checkpoint on %s: %s",
            self.device,
            resolved_path,
        )
        self.model = YOLO(resolved_path)
        self.model_path = resolved_path

        logger.info(
            "Model loaded. conf=%.3f nms_iou=%.3f imgsz=%d device=%s max_det=%d",
            self.confidence,
            self.iou,
            self.image_size,
            self.device,
            self.max_det,
        )
        return self

    def predict(self, frame) -> List:
        """Run inference on one frame and return a materialized Results list."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        if frame is None:
            raise ValueError("Input frame is None")

        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.image_size,
            device=self.device,
            max_det=self.max_det,
            stream=False,
            verbose=False,
        )
        return list(results)

    def unload(self) -> None:
        """Release the model reference when the pipeline stops."""
        if self.model is not None:
            logger.info("Unloading model: %s", self.model_path or "unknown")
        self.model = None
        self.model_path = None

    def get_inference_settings(self) -> dict:
        """Return the active inference parameters for logging/reproducibility."""
        return {
            "confidence": self.confidence,
            "nms_iou": self.iou,
            "image_size": self.image_size,
            "device": self.device,
            "max_det": self.max_det,
        }
