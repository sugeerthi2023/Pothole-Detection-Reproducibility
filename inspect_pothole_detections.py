"""
Inspect pothole detections on sampled frames from a recorded CCTV video.

Run from the project root:
    python inspect_pothole_detections.py

Optional:
    python inspect_pothole_detections.py --every-seconds 2
    python inspect_pothole_detections.py --confidence 0.20

Outputs:
    inspection_output/
        detections.csv
        annotated_frames/
            frame_00000000.jpg
            ...

Only sampled frames containing at least one detection are saved as annotated
images. The CSV records every detection, including bounding-box dimensions,
area fraction, and whether the box touches an image boundary.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_VIDEO = (
    PROJECT_ROOT
    / "videos"
    / "day_road.mp4"
)
DEFAULT_MODEL = PROJECT_ROOT / "models" / "pothole.pt"
DEFAULT_OUTPUT = PROJECT_ROOT / "inspection_output_day_road"


CSV_FIELDS = [
    "frame_index",
    "video_time_seconds",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "box_width",
    "box_height",
    "box_area_fraction",
    "touches_left_edge",
    "touches_top_edge",
    "touches_right_edge",
    "touches_bottom_edge",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pothole detection on sampled CCTV video frames."
    )
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--every-seconds",
        type=float,
        default=5.0,
        help="Sample one frame at this interval (default: 5 seconds).",
    )
    parser.add_argument("--confidence", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--edge-tolerance",
        type=float,
        default=0.02,
        help="Fraction of image width/height treated as an edge zone (default: 0.02).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    video_path = args.video.expanduser().resolve()
    model_path = args.model.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    frames_dir = output_dir / "annotated_frames"

    if not video_path.is_file():
        print(f"ERROR: Video file not found:\n{video_path}")
        return 1
    if not model_path.is_file():
        print(f"ERROR: Model file not found:\n{model_path}")
        return 1
    if args.every_seconds <= 0:
        print("ERROR: --every-seconds must be greater than zero.")
        return 1
    if not 0.0 <= args.confidence <= 1.0:
        print("ERROR: --confidence must be between 0 and 1.")
        return 1
    if not 0.0 <= args.iou <= 1.0:
        print("ERROR: --iou must be between 0 and 1.")
        return 1
    if not 0.0 <= args.edge_tolerance < 0.5:
        print("ERROR: --edge-tolerance must be between 0 and 0.5.")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "detections.csv"

    print(f"Video: {video_path}")
    print(f"Model: {model_path}")
    print(f"Output: {output_dir}")
    print(f"Sampling interval: {args.every_seconds:g} seconds")
    print("Loading YOLO model on CPU...")

    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERROR: OpenCV could not open the video:\n{video_path}")
        return 1

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        cap.release()
        print("ERROR: Video FPS could not be read.")
        return 1

    frame_step = max(1, int(round(fps * args.every_seconds)))
    duration = total_frames / fps if total_frames > 0 else 0.0

    print(
        f"Video properties: {frame_width}x{frame_height}, "
        f"{fps:.3f} FPS, {total_frames} frames, "
        f"duration approximately {duration:.1f} seconds."
    )
    print(f"Processing every {frame_step} frames.")

    total_sampled = 0
    sampled_with_detections = 0
    total_detections = 0
    edge_zone_x = frame_width * args.edge_tolerance
    edge_zone_y = frame_height * args.edge_tolerance

    try:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            writer.writeheader()

            frame_index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame_index % frame_step == 0:
                    total_sampled += 1
                    result = model.predict(
                        source=frame,
                        conf=args.confidence,
                        iou=args.iou,
                        imgsz=args.imgsz,
                        device="cpu",
                        max_det=300,
                        verbose=False,
                    )[0]

                    boxes = result.boxes
                    detection_count = 0 if boxes is None else len(boxes)

                    if detection_count:
                        sampled_with_detections += 1
                        total_detections += detection_count

                        # Ultralytics annotates the original sampled frame.
                        annotated = result.plot()

                        image_name = f"frame_{frame_index:08d}.jpg"
                        image_path = frames_dir / image_name
                        if not cv2.imwrite(str(image_path), annotated):
                            print(f"WARNING: Could not save {image_path}")

                        for box in boxes:
                            xyxy = box.xyxy[0].cpu().tolist()
                            x1, y1, x2, y2 = [float(v) for v in xyxy]
                            confidence = float(box.conf[0].cpu().item())
                            class_id = int(box.cls[0].cpu().item())
                            class_name = str(result.names.get(class_id, class_id))

                            box_width = max(0.0, x2 - x1)
                            box_height = max(0.0, y2 - y1)
                            box_area_fraction = (
                                (box_width * box_height)
                                / float(frame_width * frame_height)
                                if frame_width > 0 and frame_height > 0
                                else 0.0
                            )

                            writer.writerow(
                                {
                                    "frame_index": frame_index,
                                    "video_time_seconds": round(frame_index / fps, 3),
                                    "class_id": class_id,
                                    "class_name": class_name,
                                    "confidence": round(confidence, 6),
                                    "x1": round(x1, 2),
                                    "y1": round(y1, 2),
                                    "x2": round(x2, 2),
                                    "y2": round(y2, 2),
                                    "box_width": round(box_width, 2),
                                    "box_height": round(box_height, 2),
                                    "box_area_fraction": round(box_area_fraction, 6),
                                    "touches_left_edge": x1 <= edge_zone_x,
                                    "touches_top_edge": y1 <= edge_zone_y,
                                    "touches_right_edge": x2 >= frame_width - edge_zone_x,
                                    "touches_bottom_edge": y2 >= frame_height - edge_zone_y,
                                }
                            )

                    if total_sampled % 20 == 0:
                        print(
                            f"Sampled {total_sampled} frames; "
                            f"frames with detections: {sampled_with_detections}; "
                            f"detections: {total_detections}."
                        )

                frame_index += 1

    except KeyboardInterrupt:
        print("\nStopped by user. Saving results collected so far.")
    finally:
        cap.release()

    print("\nInspection finished.")
    print(f"Sampled frames: {total_sampled}")
    print(f"Frames containing detections: {sampled_with_detections}")
    print(f"Total detections in sampled frames: {total_detections}")
    print(f"Detection CSV: {csv_path}")
    print(f"Annotated frames: {frames_dir}")
    print(
        "\nNote: these are frame-level detections, not unique potholes "
        "or ground-truth accuracy measurements."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
