"""Image-based spatial association for pothole detections.

This module preserves the visual provenance of a pothole detection using its
video source, frame index, bounding box, image centroid, and temporal track ID.

It deliberately does not estimate GPS coordinates, physical road coordinates,
or geographic distances. Such estimates would require additional calibration
or geospatial information that is outside the current CCTV-only framework.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence, List


class SpatialMapper:
    """Create image-space location metadata for pothole detections."""

    def __init__(self, config_path: Optional[str] = None) -> None:
        # Retain the argument for compatibility with earlier initialisation
        # calls, but no pole-map or geographic configuration is loaded.
        self.config_path = config_path

    @staticmethod
    def _validate_bbox(bbox: Sequence[float]) -> List[float]:
        if len(bbox) != 4:
            raise ValueError("bbox must contain [x1, y1, x2, y2].")

        values = [float(value) for value in bbox]
        x1, y1, x2, y2 = values

        if x2 <= x1 or y2 <= y1:
            raise ValueError("bbox must define a positive-area rectangle.")

        return values

    @staticmethod
    def _frame_dimensions(
        frame_shape: Optional[Sequence[int]],
    ) -> Optional[Dict[str, int]]:
        if frame_shape is None or len(frame_shape) < 2:
            return None

        height, width = int(frame_shape[0]), int(frame_shape[1])
        if height <= 0 or width <= 0:
            return None

        return {"width": width, "height": height}

    @staticmethod
    def _centroid(
        bbox: Sequence[float],
        dimensions: Optional[Dict[str, int]],
    ) -> Dict[str, Any]:
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        result: Dict[str, Any] = {"x_pixels": round(cx, 3), "y_pixels": round(cy, 3)}

        if dimensions:
            result["x_normalised"] = round(cx / dimensions["width"], 6)
            result["y_normalised"] = round(cy / dimensions["height"], 6)

        return result

    def map_detection(
        self,
        bbox: Sequence[float],
        source_id: Optional[str] = None,
        frame_index: Optional[int] = None,
        frame_shape: Optional[Sequence[int]] = None,
        track_id: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Return image-space provenance for one detected pothole.

        Args:
            bbox: Bounding box [x1, y1, x2, y2] in the processed frame.
            source_id: CCTV/video identifier or video filename.
            frame_index: Source-video frame index, preferably zero-based.
            frame_shape: Frame shape in OpenCV order (height, width, channels).
            track_id: Temporal validator's object/track identifier.

        Returns:
            A dictionary containing source and image-space location metadata.
            No geographic or real-world coordinates are inferred.
        """
        validated_bbox = self._validate_bbox(bbox)
        dimensions = self._frame_dimensions(frame_shape)

        resolved_source = (
            os.path.basename(str(source_id))
            if source_id not in (None, "")
            else "SOURCE_UNKNOWN"
        )

        if frame_index is not None:
            frame_index = int(frame_index)
            if frame_index < 0:
                raise ValueError("frame_index must be non-negative.")

        return {
            "source_id": resolved_source,
            "frame_index": frame_index,
            "track_id": track_id,
            "bbox_xyxy": validated_bbox,
            "frame_dimensions": dimensions,
            "image_centroid": self._centroid(validated_bbox, dimensions),
            "spatial_reference": "image_space",
        }

    def map_pothole_detection(
        self,
        bbox: Sequence[float],
        source_id: Optional[str] = None,
        frame_index: Optional[int] = None,
        frame_shape: Optional[Sequence[int]] = None,
        track_id: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Compatibility-friendly explicit alias for pothole event mapping."""
        return self.map_detection(
            bbox=bbox,
            source_id=source_id,
            frame_index=frame_index,
            frame_shape=frame_shape,
            track_id=track_id,
        )
