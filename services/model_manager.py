"""Pothole-only model manager for the CCTV inference pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

from runtime.laptop_runtime import YOLOCPUInference
from runtime.jetson_runtime import TensorRTInference

logger = logging.getLogger("PotholeProject.ModelManager")


class ModelManager:
    """Load and manage the pothole detector only."""

    PIPELINE_MODELS = {
        "pothole": ["pothole.pt"],
    }

    def __init__(
        self,
        test_mode: bool = True,
        model_dir: str = "models",
        confidence: float = 0.20,
        iou: float = 0.70,
        image_size: int = 640,
        device: str = "cpu",
        max_det: int = 300,
    ) -> None:
        self.test_mode = bool(test_mode)

        project_root = Path(__file__).resolve().parents[1]
        supplied_model_dir = Path(model_dir).expanduser()
        if not supplied_model_dir.is_absolute():
            supplied_model_dir = project_root / supplied_model_dir
        self.model_dir = supplied_model_dir.resolve()

        self.inference_settings = {
            "confidence": float(confidence),
            "iou": float(iou),
            "image_size": int(image_size),
            "device": str(device),
            "max_det": int(max_det),
        }
        self.active_models: Dict[str, object] = {}

        if not 0.0 <= self.inference_settings["confidence"] <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if not 0.0 <= self.inference_settings["iou"] <= 1.0:
            raise ValueError("iou must be between 0 and 1")
        if self.inference_settings["image_size"] <= 0:
            raise ValueError("image_size must be positive")
        if self.inference_settings["max_det"] <= 0:
            raise ValueError("max_det must be positive")

    def _get_engine(self):
        """Create the selected inference runtime."""
        if self.test_mode:
            return YOLOCPUInference(
                confidence=self.inference_settings["confidence"],
                iou=self.inference_settings["iou"],
                image_size=self.inference_settings["image_size"],
                device=self.inference_settings["device"],
                max_det=self.inference_settings["max_det"],
            )
        return TensorRTInference()

    def load_pipeline(self, pipeline_type: str) -> None:
        """Load the pothole checkpoint and release any previously loaded model."""
        if pipeline_type not in self.PIPELINE_MODELS:
            raise ValueError(
                f"Unsupported pipeline '{pipeline_type}'. "
                "This project supports only the 'pothole' pipeline."
            )

        self.unload_all()
        loaded: Dict[str, object] = {}

        try:
            for model_name in self.PIPELINE_MODELS[pipeline_type]:
                model_path = self.model_dir / model_name
                if not model_path.is_file():
                    raise FileNotFoundError(
                        f"Required pothole model not found: {model_path}"
                    )

                engine = self._get_engine()
                loaded_engine = engine.load_model(str(model_path))
                loaded[model_name] = (
                    loaded_engine if loaded_engine is not None else engine
                )
                logger.info("Loaded pothole model from %s", model_path)

        except Exception:
            for engine in loaded.values():
                unload = getattr(engine, "unload", None)
                if callable(unload):
                    try:
                        unload()
                    except Exception:
                        logger.exception("Could not release a partially loaded model")
            self.active_models.clear()
            raise

        self.active_models = loaded

    def unload_all(self) -> None:
        """Release all active model runtimes."""
        for model_name, engine in list(self.active_models.items()):
            unload = getattr(engine, "unload", None)
            if callable(unload):
                try:
                    unload()
                except Exception:
                    logger.exception("Failed to unload model '%s'", model_name)
        self.active_models.clear()

    def get_model(self, model_name: str):
        return self.active_models.get(model_name)

    def get_active_model_names(self) -> list[str]:
        return list(self.active_models.keys())
