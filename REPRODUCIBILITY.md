# Reproducibility Guide

## 1. Purpose and scope

This document describes the software environment, dataset organisation,
detector-training configuration, evaluation settings and principal
processing stages used in the pothole-detection and alert-generation
study.

The documented detector experiment is the December 2026 YOLOv11s
experiment. Values from earlier experiments are not combined with this
configuration.

The repository provides source code and configuration files for
inspecting and reproducing the software workflow. The research dataset
and trained model checkpoint are not included because of applicable
third-party licensing and institutional access restrictions.

## 2. Software environment

The project uses the packages listed in `requirements.txt`:

  Package           Requirement
  --------------- -------------
  FastAPI             `>=0.115`
  Uvicorn              `>=0.30`
  Ultralytics           `>=8.3`
  OpenCV               `>=4.10`
  python-dotenv         `>=1.0`
  HTTPX                `>=0.27`
  Pydantic              `>=2.8`
  PyYAML                `>=6.0`

The December 2026 detector-training run recorded Ultralytics version
`8.4.224`. Exact Python, PyTorch, CUDA and hardware versions for that
run are not specified because they have not been confirmed in the
retained experimental record.

Install the listed dependencies from the repository root:

``` bash
python -m pip install -r requirements.txt
```

The requirements file specifies minimum versions rather than a fully
pinned environment. It therefore does not, by itself, guarantee an
identical package environment.

## 3. Dataset organisation

The selected detector is a single-class pothole detector trained using
1,500 images containing 2,860 annotated pothole instances.

  Partition         Images   Annotated pothole instances   Empty images
  ------------ ----------- ----------------------------- --------------
  Training           1,200                         2,302             77
  Validation           150                           259              5
  Test                 150                           299              4
  **Total**      **1,500**                     **2,860**         **86**

The image-level split used an 80:10:10 allocation. It should not be
interpreted as a camera-level or scene-level independent split.

The dataset is not included in this repository. Publicly sourced images
remain subject to their respective copyright and licence terms.
Institutionally restricted material is subject to the relevant access
and use conditions. See the repository's Data and Code Availability
statement and any accompanying dataset-licensing documentation for
further details.

## 4. Detector training configuration

The selected detector was a one-class YOLOv11s model.

  Setting                           Recorded value
  --------------------------------- -----------------
  Model                             YOLOv11s
  Detection classes                 1 (`pothole`)
  Training date                     1 December 2026
  Ultralytics version               8.4.224
  Optimizer                         AdamW
  Requested maximum epochs          150
  Early-stopping patience           50
  Epoch at which training stopped   118
  Batch size                        16
  Image size                        640
  Random seed                       0
  Selected checkpoint               `best.pt`

The retained checkpoint was identified by the following SHA-256 value:

``` text
bf90ba8ffed54a492848e6131c911974bc2ef72567febc94d8a4351117edc2de
```

The checkpoint itself is not distributed in this repository. The hash
identifies the retained checkpoint; it is not a downloadable repository
artefact.

Training settings not established by the retained record, including
exact learning rate, momentum, weight decay, Python version, PyTorch
version and CUDA version, are intentionally not specified.

## 5. Detector evaluation settings and results

The selected model was evaluated on the 150-image held-out test set. The
recorded evaluation settings were:

  Setting                                     Value
  ----------------------------------------- -------
  Image size                                    640
  Confidence argument used for evaluation     0.001
  IoU argument used for evaluation              0.6
  Evaluation device                             CPU

  Metric           Validation set   Held-out test set
  -------------- ---------------- -------------------
  Precision                 0.491               0.654
  Recall                    0.465               0.548
  F1-score                  0.477               0.597
  mAP@0.5                   0.463               0.581
  mAP@0.5:0.95              0.198               0.236

The maximum test-set F1-score was 0.597 at a confidence threshold of
approximately 0.218. This is the F1-maximising point observed on the
test set; it is not described as a threshold selected using the
validation set.

The evaluation confidence argument (`0.001`) is distinct from the
candidate-detection confidence floor used in the operational pipeline.
These settings serve different purposes and should not be treated as
interchangeable.

## 6. Video processing and event confirmation

The pipeline processes video frames and applies temporal confirmation
and spatial de-duplication before generating maintenance alerts.

The documented processing logic includes:

1.  **Frame sampling:** every third source frame is sampled.
2.  **Object detection:** the YOLOv11s detector generates frame-level
    pothole candidate detections.
3.  **Temporal association:** candidate detections are associated across
    processed frames using an IoU threshold of 0.40.
4.  **Track confirmation:** a track is confirmed after five successful
    matches. Up to two consecutive missed processed frames are permitted
    before the track is discarded.
5.  **Spatial de-duplication:** confirmed detections are spatially
    consolidated so repeated observations of the same location do not
    automatically become separate maintenance events. The documented
    centroid-association radius is 50 pixels at the 640-pixel processing
    width.
6.  **Event logging:** confirmed, spatially unique pothole events are
    recorded for subsequent review and reporting.
7.  **Alert escalation:** the notification mechanism uses three
    count-based tiers, triggered at 1, 3 and 6 unique confirmed events,
    respectively.
8.  **Notification:** Telegram is used to deliver maintenance alerts.

The operational candidate-detection confidence floor documented for the
pipeline is 0.20. This is distinct from the confidence argument used for
detector evaluation and from the test-set F1-maximising point reported
above.

These settings describe the implemented processing configuration. They
should not be interpreted as evidence of independently measured
event-level precision or recall.

## 7. Running the application

The repository includes `main.py` as the application entry point and
YAML configuration files for application and scheduling settings.

After installing dependencies and reviewing the configuration files, the
recorded manual pothole execution command is:

``` bash
python main.py --run-pothole-now
```

The command depends on the required application configuration and model
checkpoint being available at the expected local paths. The trained
checkpoint is not included in the public repository, so inference cannot
be run from a fresh clone without obtaining an appropriately authorised
checkpoint and configuring its path.

Telegram notification delivery requires the user's own bot credentials.
Do not commit bot tokens or other credentials to the repository. Use
local environment variables or an untracked environment file for
secrets.

## 8. Data, model and credential restrictions

The complete dataset and trained model checkpoint are not included in
this repository. Their access and use remain subject to applicable
third-party licences and institutional permissions.

Institutionally restricted CCTV recordings and derived frames must not
be redistributed through this repository. Access to such material must
follow the relevant institution's authorisation and handling
requirements.

No Telegram bot token, password, API key or other secret credential
should be committed to version control.

## 9. Reproducibility limitations

This guide documents the selected detector configuration and implemented
processing workflow. Exact environment recreation is limited by the
absence of a fully pinned environment lock file and by the
non-distribution of the dataset and trained checkpoint.

The dataset split is image-level, not camera-level or scene-level. The
reported detector metrics describe performance on the stated held-out
image partition and should not be interpreted as an independent
cross-camera field evaluation.

The retained records do not establish a verified end-to-end throughput
or latency result for the selected December 2026 experiment. No such
performance figure is claimed in this guide.
