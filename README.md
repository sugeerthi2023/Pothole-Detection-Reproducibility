# Pothole Detection and Temporal Event Monitoring

## Overview

This repository contains the source code for a YOLOv11s-based pothole detection and temporal event monitoring framework developed for road infrastructure facility management.

The current implementation processes prerecorded video, detects potholes, associates detections across processed frames, confirms candidate events using temporal validation, and records confirmed events in daily CSV logs. Optional Telegram notifications are supported when the required credentials are configured.

The repository is intended to support inspection of the implementation and reproducibility of the software workflow described in the associated research.

## System Workflow

1. **Video input:** Read prerecorded road video using OpenCV.
2. **Object detection:** Apply a trained YOLOv11s pothole detection model.
3. **Temporal association:** Associate detections across processed frames using Intersection over Union (IoU).
4. **Event confirmation:** Apply a persistence requirement before confirming a pothole track.
5. **Spatial metadata:** Preserve image-space information, including source video, frame index, bounding box, centroid, and track ID.
6. **Event logging:** Record confirmed events in daily CSV files.
7. **Notifications:** Optionally send Telegram alerts when credentials are configured.

## Implementation Details

The current pipeline uses the following temporal validation settings:

- Pothole confirmation requirement: five matched observations.
- IoU association threshold: 0.40.
- Miss tolerance: up to two consecutive processed-observation misses before track retirement.

The five-observation requirement should not be interpreted as five strictly consecutive video frames. Missed observations may occur without immediately retiring a track.

Spatial metadata is maintained in image coordinates. The current implementation does not estimate GPS coordinates, geographic distances, or physical road locations.

## Current Scope and Limitations

- The current implementation is designed for prerecorded-video inference.
- Live CCTV deployment has not been established by this repository.
- Real-time performance and end-to-end latency have not been benchmarked.
- Jetson Orin Nano deployment has not been validated.
- The Jetson runtime currently contains placeholder functionality and is not a working TensorRT inference implementation.
- Temporal track IDs do not necessarily represent unique physical potholes.
- Detection and event confirmation should not be interpreted as verified maintenance outcomes.

## Repository Contents

The repository will contain the core Python implementation, configuration files, dependency information, and supporting documentation required to inspect and run the available software workflow.

## Model and Dataset

The trained model checkpoint and original dataset are not included in this repository at present. Their availability and redistribution permissions must be established separately.

Users intending to execute the pipeline must provide an authorised model checkpoint and suitable prerecorded video input, and configure the corresponding file paths.

## Execution

The application supports a manual pothole inference run using prerecorded video.

After configuring the model path, video source, dependencies, and application settings, execute:

```bash
python main.py --run-pothole-now
```

The `--run-pothole-now` argument manually triggers one pothole inference run. It is particularly relevant when `TEST_MODE` is enabled, because automatic scheduled execution is disabled in that mode.

Confirmed pothole events are written to daily CSV files in the configured logging directory. Telegram notifications are optional and require the environment variables `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` to be configured.

Press `Ctrl+C` to stop the application.

## Licence

The original repository source code is released under the MIT License, subject to the rights of third-party components and materials.

## Citation

Citation information will be provided in the repository's `CITATION.cff` file once the bibliographic details of the associated research publication are finalised.
