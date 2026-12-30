# Pothole Detection and Temporal Event Monitoring

## Overview

This repository contains the source code for a YOLOv11s-based pothole detection and temporal event monitoring framework developed to support road infrastructure facility management.

The implementation processes prerecorded road video, detects potholes, associates detections across processed frames, confirms persistent pothole tracks through temporal validation, and records confirmed events in CSV logs. Optional Telegram notifications are supported when the required credentials are configured.

The repository is intended to support inspection of the software implementation and reproducibility of the detection-to-alert workflow described in the associated research.

## System Workflow

1. Video Input: Read prerecorded road video using OpenCV.
2. Object Detection: Apply a trained YOLOv11s pothole detection model.
3. Temporal Association: Associate detections across processed frames using Intersection over Union (IoU).
4. Event Confirmation: Apply a persistence requirement before confirming a pothole track.
5. Spatial Metadata: Maintain image-space information, including source video, frame index, bounding box, centroid and track ID.
6. Event Logging: Record confirmed pothole events in CSV files.
7.Notifications: Optionally generate Telegram notifications when the required credentials are configured.

## Implementation Details

The current pipeline uses the following temporal validation settings:

- Pothole confirmation requirement: five matched observations.
- IoU association threshold: 0.40.
- Miss tolerance: up to two consecutive missed processed observations before track retirement.

The five-observation requirement does not mean that detections must occur in five strictly consecutive processed frames. A track may tolerate up to two consecutive missed processed observations before retirement.

Spatial metadata is maintained in image coordinates. The current implementation does not estimate GPS coordinates, geographic distances or physical road locations.

## Current Scope and Limitations

- The current implementation has been evaluated using prerecorded video.
- Live CCTV deployment has not been established.
- Real-time performance and end-to-end latency have not been benchmarked.
- Deployment on the NVIDIA Jetson Orin Nano has not been validated.
- The Jetson runtime contains placeholder functionality and is not a working TensorRT inference implementation.
- Temporal track IDs do not necessarily represent uniquely identified physical potholes.
- Detection and event confirmation do not constitute verified maintenance outcomes.

## Repository Contents

The repository contains the Python implementation, configuration files, dependency information and supporting documentation for the available software workflow.

Refer to the repository directory structure and individual module descriptions for details of the implementation.

## Model and Dataset

The trained model checkpoint and original dataset are not included in this repository. Their availability and redistribution permissions must be established separately.

To execute the pipeline, users must provide an authorised model checkpoint and suitable prerecorded video input, and configure the corresponding file paths.

## Execution

The application supports a manual pothole inference run using prerecorded video.

After installing the required dependencies and configuring the model path, video source and application settings, execute:

```bash
python main_registry_integrated.py --run-pothole-now
```

The `--run-pothole-now` argument manually triggers one pothole inference run. It is particularly relevant when `TEST_MODE` is enabled, because automatic scheduled execution is disabled in that mode.

Confirmed pothole events are written to daily CSV files in the configured logging directory. Telegram notifications are optional and require the environment variables `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` to be configured.

Press `Ctrl+C` to stop the application.

## Licence

The repository source code is released under the MIT License, subject to applicable third-party software and material licences. The licence does not grant redistribution rights to restricted datasets, CCTV footage or third-party images.

## Citation

Citation information will be provided in the repository's CITATION.cff file once the bibliographic details of the associated research publication are finalised.
