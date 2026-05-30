# Hand-Object Interaction (HOI) Recognition — CCTV AI Pipeline

**Project Classification:** Retail Surveillance · Real-Time Computer Vision · Behavioral Analytics  
**Technology Stack:** MediaPipe Hands · YOLOv8 · OpenCV · Python 3.10+  
**Document Status:** Production Baseline v1.0

---

## Table of Contents

1. [Repository Overview & System Vision](#1-repository-overview--system-vision)
2. [Monorepo Architectural Directory Layout](#2-monorepo-architectural-directory-layout)
3. [Complete Setup & Environmental Alignment](#3-complete-setup--environmental-alignment)
4. [End-to-End Pipeline Execution Guide](#4-end-to-end-pipeline-execution-guide)
5. [Core Decision Logic & Mathematical Concepts](#5-core-decision-logic--mathematical-concepts)

---

## 1. Repository Overview & System Vision

Modern retail environments are among the most hostile operational contexts for automated visual intelligence systems. A typical shopping mall introduces dense, constantly shifting crowds, unpredictable illumination from overhead spotlights and storefront displays, aggressive background clutter from product shelving, and severe occlusion patterns where customer hands intermittently disappear behind product faces, shelf edges, and adjacent items. These environmental conditions systematically defeat naive, single-model object tracking approaches.

This repository implements a **real-time Hand-Object Interaction (HOI) Recognition Pipeline** engineered specifically for CCTV deployment in retail mall environments. The system's fundamental architectural decision is a **Two-Stream Decoupled Design** — the visual intelligence problem is deliberately split into two independent, specialised inference streams that operate on different colour configurations of the exact same frame matrix and are fused deterministically at a downstream decision layer.

### Stream A — Kinematic Structural Tracking (MediaPipe Hands, RGB)

The RGB frame is submitted to Google's MediaPipe Hands framework, which runs a two-stage Single-Shot Detector (SSD) network. The first stage localises the palm (a geometrically rigid, pose-invariant structure). The second stage regresses a precise **21-point three-dimensional keypoint tensor** spanning the complete hand anatomy — wrist root, metacarpal base joints, interphalangeal joints, and all five fingertips. This gives the system sub-pixel knowledge of where each part of the hand is in every frame.

### Stream B — Spatial Boundary Tracking (YOLOv8 Object Detection, BGR)

Concurrently, the unmodified BGR frame is submitted to the YOLOv8 anchor-free detection backbone. Its decoupled prediction head regresses axis-aligned bounding boxes `[x_min, y_min, x_max, y_max, class_id, confidence]` around all retail item instances present in the scene. Detections are filtered to a configurable confidence floor (default: 0.45) and a retail class whitelist to suppress background noise.

### Spatio-Temporal Fusion Layer

The two streams are fused by a deterministic **Spatio-Temporal Interaction Fusion Layer** that:

1. Resolves the coordinate space disparity between MediaPipe's relative `[0.0, 1.0]` landmark space and YOLOv8's absolute pixel bounding boxes via linear de-normalization.
2. Applies a **Point-in-Polygon (PIP)** geometric containment test to determine — with frame-level precision — whether the Index Finger Tip (Landmark ID 8) or Thumb Tip (Landmark ID 4) intersects any active retail item bounding box.
3. Drives a deterministic **IDLE / INTERACTING state machine** with a 3-frame temporal hold window to suppress flickering during brief landmark dropout events.
4. Emits timestamped, structured event logs to CSV and JSON on every state transition.

---

## 2. Monorepo Architectural Directory Layout

```
hoi_pipeline/
│
├── config/
│   └── global_config.yaml          # Global runtime parameters: EMA alpha, temporal hold
│                                   # frames, confidence thresholds, output codec settings
│
├── ingestion/
│   ├── video_loader.py             # OpenCV VideoCapture wrapper — BGR/RGB dual-path frame
│   │                               # allocation; yields (frame_bgr, frame_rgb) per frame
│   ├── frame_extractor.py          # Dataset frame sampler — extracts every Nth frame from
│   │                               # an .mp4 to JPEG for custom pose annotation workflows
│   └── stream_config.yaml          # Declarative YAML: source_path, target resolution,
│                                   # frame sampling interval, output directory paths
│
├── streams/
│   ├── base_stream.py              # Abstract Base Class defining the shared interface
│   │                               # (process_frame, get_results) both streams must honour
│   ├── hand_stream.py              # Stream A: MediaPipe Hands initialisation, 21-keypoint
│   │                               # landmark extraction, EMA smoothing, temporal holdover
│   └── object_stream.py            # Stream B: YOLOv8 inference wrapper — loads checkpoint,
│                                   # runs forward pass on BGR frame, filters by confidence
│                                   # threshold and retail class whitelist
│
├── pipeline/
│   ├── fusion_engine.py            # Primary HOI decision engine: coordinate de-normalization,
│   │                               # PIP intersection testing, IDLE/INTERACTING state machine
│   ├── motion_analyzer.py          # Temporal motion analysis: palm centroid EMA tracking,
│   │                               # Euclidean displacement, STATIC/LOW/ACTIVE classification
│   ├── interaction_logger.py       # Structured telemetry engine — writes state transition
│   │                               # events to ISO-8601-prefixed CSV and JSON targets
│   └── run_pipeline.py             # Master executable entry point: instantiates all layers,
│                                   # drives the primary frame loop, orchestrates teardown
│
├── renderer/
│   ├── canvas_painter.py           # State-free annotation painter — hand skeleton wireframe,
│   │                               # bounding boxes, HUD telemetry panel via OpenCV primitives
│   └── video_writer.py             # cv2.VideoWriter wrapper — codec selection (mp4v), frame
│                                   # dimension validation, sequential serialization to disk
│
├── dataset/
│   ├── raw_frames/                 # Destination for frames extracted by frame_extractor.py;
│   │                               # high-quality JPEGs (95%) ready for manual annotation
│   ├── annotations/                # CVAT / Roboflow YOLO keypoint format exports (.txt + classes.txt)
│   ├── yolo_pose_export/           # Final YOLOv8-Pose training package: train/val/test splits
│   │   └── data.yaml               # YOLO dataset descriptor: class names, split paths, nc count
│   └── augmentation_config.yaml    # Albumentations pipeline: motion blur, random shadows,
│                                   # brightness/contrast shift, bounding box crop, H-flip
│
├── models/
│   ├── pretrained/                 # Upstream Ultralytics weights (yolov8n.pt, yolov8n-pose.pt)
│   │                               # treated as read-only baselines; never modified in-place
│   ├── finetuned/                  # Custom fine-tuned checkpoints from mall dataset training
│   │                               # runs; named by run ID and epoch (hoi_pose_run3_ep50.pt)
│   └── training_runs/              # Ultralytics training artefacts: weights/, results.csv,
│                                   # confusion matrices, loss curves per experiment
│
├── outputs/
│   ├── annotated_output.mp4        # Rendered video with full visual overlays: hand skeleton,
│   │                               # bounding boxes, motion labels, interaction state indicators
│   └── interaction_log_*.json/.csv # ISO-8601 timestamped structured event logs of all
│                                   # detected HOI transitions for forensic/analytics review
│
├── tests/
│   └── ...                         # Unit and integration tests: stream validators, fusion
│                                   # edge-case tests, coordinate normalization checks
│
├── requirements.txt                # Pinned dependency manifest — ensures reproducible builds
└── README.md                       # This document
```

---

## 3. Complete Setup & Environmental Alignment

### 3.1 Clone the Repository

```bash
git clone https://github.com/your-org/hoi_pipeline.git
cd hoi_pipeline
```

### 3.2 Provision a Virtual Environment

```bash
python3 -m venv venv
```

### 3.3 Activate the Shell Environment

```bash
# macOS / Linux
source venv/bin/activate

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
```

### 3.4 Install Pinned Dependencies

```bash
pip install -r requirements.txt
```

### 3.5 Prepare Mandatory Project Directories

Several pipeline modules will raise `FileNotFoundError` exceptions if their
target directories do not exist on disk before execution. Run the following
command once after cloning to pre-create all required folders:

```bash
mkdir -p models/pretrained \
          models/finetuned \
          models/training_runs \
          outputs \
          dataset/raw_frames \
          dataset/annotations \
          dataset/yolo_pose_export
```

### 3.6 Download Pretrained YOLO Weights

```bash
# Download the YOLOv8 nano detection and pose checkpoints
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt'); YOLO('yolov8n-pose.pt')"
mv yolov8n.pt models/pretrained/
mv yolov8n-pose.pt models/pretrained/
```

### 3.7 Configure the Stream Source

Edit `ingestion/stream_config.yaml` to point at your target video:

```yaml
stream:
  source_path: "/path/to/your/retail_footage.mp4"
  target_width: 1280
  target_height: 720
  frame_interval: 5
  output_dir: "outputs"
```

---

## 4. End-to-End Pipeline Execution Guide

### 4.1 Build a Custom Training Dataset (Optional)

To extract raw frames from your source video for custom YOLOv8-Pose annotation:

```bash
python ingestion/frame_extractor.py
```

Extracted frames are written to `dataset/raw_frames/` as 95%-quality JPEGs,
sampled at the interval configured in `ingestion/stream_config.yaml`.
Import these frames into CVAT or Roboflow for hand keypoint annotation.

### 4.2 Execute the Live HOI Recognition Pipeline

```bash
python pipeline/run_pipeline.py
```

The master orchestration loop:

1. Reads source video from the path declared in `ingestion/stream_config.yaml`.
2. Drives the dual-stream inference frame loop.
3. Logs state transitions in real-time to `outputs/`.
4. Prints a heartbeat summary to the terminal every 50 frames.
5. Cleanly releases all resources and finalizes the output video on exit.

### 4.3 Pipeline Inputs

| Input | Location | Description |
|---|---|---|
| Source video | `stream.source_path` (YAML) | Raw CCTV footage in H.264/MP-4 format |
| Global config | `config/global_config.yaml` | EMA alpha, hold frames, confidence thresholds |
| YOLOv8 weights | `models/pretrained/yolov8n.pt` | Object detection backbone checkpoint |
| MediaPipe | Runtime download | Bundled with the `mediapipe` package |

### 4.4 Pipeline Deliverables

| Output | Location | Description |
|---|---|---|
| Annotated video | `outputs/annotated_output.mp4` | Full visual overlays: skeleton, boxes, HUD, state labels |
| JSON event log | `outputs/interaction_log_YYYYMMDD_HHMMSS.json` | Machine-readable structured HOI event array |
| CSV event log | `outputs/interaction_log_YYYYMMDD_HHMMSS.csv` | Flat tabular transition log for analytics pipelines |

All logs are prefixed with ISO-8601 timestamps and contain only **state transition events** (IDLE → INTERACTING and INTERACTING → IDLE), never redundant same-state rows.

---

## 5. Core Decision Logic & Mathematical Concepts

### 5.1 Linear Coordinate De-Normalization

MediaPipe Hands outputs landmark coordinates in a normalized relative space bounded by `[0.0, 1.0]`. YOLOv8 bounding boxes are expressed in absolute pixel coordinates. Before any spatial comparison is geometrically valid, all hand landmarks must be projected into the shared pixel reference frame:

```
X_pixel = int( x_normalized × Frame_Width  )
Y_pixel = int( y_normalized × Frame_Height )
```

Defensive boundary clipping is applied to every coordinate to guarantee zero floating-point rounding errors exceeding 1 pixel and to prevent out-of-bounds indexing exceptions:

```
X_pixel = max( 0, min( X_pixel, Frame_Width  - 1 ) )
Y_pixel = max( 0, min( Y_pixel, Frame_Height - 1 ) )
```

Applied across all 21 landmarks per detected hand:

```python
landmarks_px = {
    i: (
        max(0, min(int(lm.x * W), W - 1)),
        max(0, min(int(lm.y * H), H - 1)),
    )
    for i, lm in enumerate(hand_landmarks.landmark)
}
```

---

### 5.2 Point-in-Polygon (PIP) Intersection Condition

Physical contact detection is evaluated as a strict **conjunctive logical product** over the pixel coordinates of the Index Finger Tip (Landmark ID 8) and Thumb Tip (Landmark ID 4) against each active object bounding box `B_j`:

```
Interaction_State(B_j) = True

    IF  ( x_min_j ≤ f_x,4 ≤ x_max_j ) AND ( y_min_j ≤ f_y,4 ≤ y_max_j )
    OR
        ( x_min_j ≤ f_x,8 ≤ x_max_j ) AND ( y_min_j ≤ f_y,8 ≤ y_max_j )
```

Where `(f_x,i, f_y,i)` are the de-normalized pixel coordinates of fingertip landmark `i`. A single intersection with either primary fingertip is sufficient to trigger an `INTERACTING` state transition — no interpolation or probabilistic scoring is introduced.

---

### 5.3 Interaction State Machine with Temporal Hold Window

To completely eliminate visual flickering caused by brief landmark dropout events (motion blur, self-occlusion, shelf-edge disappearance), the state machine implements a **3-frame temporal hold window**:

```
ON TOUCH DETECTED:
    state         = "INTERACTING"
    hold_counter  = temporal_hold_frames   # default: 3

ON TOUCH LOST (each subsequent frame):
    hold_counter -= 1

    IF hold_counter > 0:
        state = "INTERACTING"   # hold window still active — suppress flicker
    ELSE:
        state = "IDLE"          # hold exhausted — clean transition
```

State only transitions from `INTERACTING` back to `IDLE` after **4 consecutive frames** with zero registered touches (1 frame to lose the touch + 3 hold frames). This prevents single-frame noise spikes from interrupting otherwise stable interaction tracking sequences.

---

### 5.4 Exponential Moving Average (EMA) — Hand Motion Velocity Brackets

#### Palm Centroid

The structural center of the hand is defined as the geometric mean of five highly stable skeletal anchor joints — the Wrist Root (ID 0) and the four Metacarpal Base knuckles (IDs 5, 9, 13, 17):

```
cx = mean( X_0, X_5, X_9, X_13, X_17 )
cy = mean( Y_0, Y_5, Y_9, Y_13, Y_17 )
```

These joints exhibit minimal relative displacement during finger articulation, making them the most reliable fixed reference for tracking the hand's spatial position over time.

#### Euclidean Displacement

The raw frame-to-frame displacement of the palm centroid between frame `t` and `t-1`:

```
Distance_t = sqrt( (cx_t - cx_{t-1})^2 + (cy_t - cy_{t-1})^2 )
```

#### EMA Filter

Raw displacement is passed through an Exponential Moving Average filter with configurable `alpha` (default: 0.3) to suppress sub-pixel camera jitter, CCTV compression artifacts, and rapid acceleration spikes:

```
S_t = ( alpha × Distance_t ) + ( (1 - alpha) × S_{t-1} )
```

Where `S_t` is the smoothed displacement at frame `t` and `S_{t-1}` is the cached smoothed value from the previous frame.

#### Velocity State Classification Brackets

The smoothed displacement scalar is mapped to a named behavioral bracket:

| State | Condition | Interpretation |
|---|---|---|
| `STATIC` | `S_t < 3.0 px` | Hand at rest; browsing or considering |
| `LOW MOTION` | `3.0 px ≤ S_t ≤ 15.0 px` | Deliberate slow reach or item repositioning |
| `ACTIVE MOTION` | `S_t > 15.0 px` | Fast extension, grab, or shelf sweep event |

These motion state classifications are written into every interaction event log record, enriching the telemetry output with behavioral context that supports downstream forensic analysis and retail intelligence dashboards.

---

*Principal Computer Vision Architect · HOI CCTV AI Pipeline Series · Production Baseline v1.0*
