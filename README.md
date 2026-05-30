<div align="center">

# 🎯 HOI Recognition Pipeline

### Hand-Object Interaction Recognition for Real-Time Retail Surveillance

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-FF6F00?style=for-the-badge&logo=yolo&logoColor=white)](https://ultralytics.com)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Hands-00897B?style=for-the-badge&logo=google&logoColor=white)](https://mediapipe.dev)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Production%20Baseline%20v1.0-brightgreen?style=for-the-badge)]()

<br/>

**A production-grade, two-stream AI pipeline for detecting and logging human–object interactions in CCTV footage — engineered for retail environments with real-time performance.**

</div>

---

## Table of Contents

- [Project Overview](#-project-overview)
- [Problem Statement](#-problem-statement)
- [System Architecture](#-system-architecture)
- [Architecture Flow Diagram](#-architecture-flow-diagram)
- [Features](#-features)
- [Technology Stack](#-technology-stack)
- [Repository Structure](#-repository-structure)
- [Pipeline Workflow](#-end-to-end-pipeline-workflow)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Usage](#-usage)
- [Sample Input / Output](#-sample-input--output)
- [Core Decision Logic](#-core-decision-logic--mathematical-concepts)
- [Performance & Scalability](#-performance--scalability)
- [Engineering Decisions & Challenges](#-engineering-decisions--challenges)
- [Future Improvements](#-future-improvements)
- [Testing](#-testing)
- [Resume Highlights](#-resume-highlights)
- [Key Learnings](#-key-learnings)
- [License](#-license)
- [Author](#-author)

---

## 🔍 Project Overview

The **HOI Recognition Pipeline** is a real-time computer vision system designed to detect, classify, and log **Hand-Object Interaction (HOI)** events from CCTV video streams in retail environments. It combines skeletal keypoint estimation with anchor-free object detection in a **Two-Stream Decoupled Architecture**, fusing results through a deterministic spatio-temporal decision engine.

The system answers a fundamental retail intelligence question at every frame:

> *"Is a human hand actively interacting with a product — and when did that interaction begin and end?"*

Every detected interaction is logged with ISO-8601 timestamps to structured CSV and JSON outputs, supporting downstream forensic audits, shrinkage analytics, and behavioral intelligence dashboards.

---

## 🧩 Problem Statement

Modern retail CCTV environments present a uniquely hostile context for automated visual intelligence:

| Challenge | Impact on Naive Systems |
|---|---|
| Dense, shifting crowds | Landmark occlusion, ID-swap failures |
| Inconsistent overhead lighting | Feature degradation across frames |
| High-clutter shelf backgrounds | False positive object detections |
| Hand self-occlusion and motion blur | Keypoint dropout, flickering state transitions |
| Real-time throughput constraints | Latency-intolerant deployment contexts |

Single-model approaches that jointly solve detection and pose estimation fail under these conditions due to compounding uncertainty. This pipeline addresses each challenge through architectural separation of concerns — decoupling kinematic tracking from spatial boundary detection, and fusing them only at the decision layer.

---

## 🏗 System Architecture

The pipeline is organized into four functional layers that process every video frame sequentially:

```
┌─────────────────────────────────────────────────────────────┐
│                     VIDEO INGESTION LAYER                   │
│         OpenCV VideoCapture → BGR / RGB dual-path frames    │
└────────────────────────┬────────────────────────────────────┘
                         │
           ┌─────────────┴──────────────┐
           ▼                            ▼
┌──────────────────┐        ┌───────────────────────┐
│   STREAM A       │        │   STREAM B            │
│  MediaPipe Hands │        │  YOLOv8 Detection     │
│  (RGB Frame)     │        │  (BGR Frame)          │
│  21-point 3D     │        │  Anchor-free bbox     │
│  keypoint tensor │        │  [x,y,w,h,cls,conf]   │
└────────┬─────────┘        └───────────┬───────────┘
         │                              │
         └──────────────┬───────────────┘
                        ▼
┌─────────────────────────────────────────────────────────────┐
│              SPATIO-TEMPORAL FUSION LAYER                   │
│  Coordinate de-normalization → PIP intersection test →      │
│  IDLE / INTERACTING state machine (3-frame hold window)     │
└────────────────────────┬────────────────────────────────────┘
                         │
           ┌─────────────┴──────────────┐
           ▼                            ▼
┌──────────────────┐        ┌───────────────────────┐
│  RENDERER LAYER  │        │   TELEMETRY LAYER     │
│  OpenCV overlays │        │  CSV + JSON event log │
│  Skeleton + HUD  │        │  ISO-8601 timestamps  │
└──────────────────┘        └───────────────────────┘
```

### Two-Stream Decoupled Design

**Stream A — Kinematic Structural Tracking (MediaPipe Hands, RGB)**
Extracts a 21-point 3D skeletal keypoint tensor per hand, anchored at the wrist root and spanning all interphalangeal joints to fingertips. Provides sub-pixel positional knowledge of hand anatomy every frame.

**Stream B — Spatial Boundary Tracking (YOLOv8, BGR)**
Runs YOLOv8's decoupled detection head on the unmodified BGR frame, regressing axis-aligned bounding boxes for all detected retail objects above a configurable confidence threshold.

**Fusion Layer**
Resolves the coordinate space mismatch between MediaPipe's normalized `[0.0, 1.0]` landmark space and YOLOv8's absolute pixel bounding boxes, applies a Point-in-Polygon containment test on the index fingertip (ID 8) and thumb tip (ID 4), and drives a deterministic state machine with temporal holdover to suppress flicker.

---

## 📐 Architecture Flow Diagram

```mermaid
flowchart TD
    A([📹 CCTV Video Source]) --> B[VideoLoader\ningestion/video_loader.py]
    B --> C{Dual-Path\nFrame Split}
    C -->|RGB Frame| D[HandStream\nstreams/hand_stream.py\nMediaPipe Hands]
    C -->|BGR Frame| E[ObjectStream\nstreams/object_stream.py\nYOLOv8 Detection]

    D --> F[21 Keypoint Tensor\nNormalized 0.0→1.0\nEMA Smoothed]
    E --> G[Bounding Boxes\nAbsolute Pixel Coords\nFiltered by Confidence]

    F --> H[FusionEngine\npipeline/fusion_engine.py]
    G --> H

    H --> I{Point-in-Polygon\nIntersection Test}
    I -->|Touch Detected| J[INTERACTING State\n3-frame Hold Window]
    I -->|No Touch| K[IDLE State]

    J --> L[MotionAnalyzer\nEMA Velocity Brackets\nSTATIC / LOW / ACTIVE]
    K --> L

    L --> M[InteractionLogger\npipeline/interaction_logger.py]
    L --> N[CanvasPainter\nrenderer/canvas_painter.py]

    M --> O[(outputs/\ninteraction_log_*.csv\ninteraction_log_*.json)]
    N --> P[(outputs/\nannotated_output.mp4)]

    style A fill:#1a1a2e,color:#eee
    style H fill:#16213e,color:#eee
    style I fill:#0f3460,color:#eee
    style O fill:#533483,color:#eee
    style P fill:#533483,color:#eee
```

---

## ✨ Features

### Core Capabilities

- **Dual-Stream Inference Architecture** — MediaPipe Hands and YOLOv8 run as independent, parallel streams on every frame, eliminating inter-model dependency failures.
- **Sub-pixel Keypoint Tracking** — 21-point 3D hand skeleton with EMA smoothing to suppress CCTV compression artifacts and sub-pixel jitter.
- **Anchor-Free Object Detection** — YOLOv8 decoupled head with configurable confidence threshold (default 0.45) and retail class whitelist filtering.
- **Deterministic Spatio-Temporal Fusion** — Point-in-Polygon intersection test with a 3-frame temporal hold window to eliminate flickering state transitions during brief occlusion.
- **Motion Velocity Classification** — Palm centroid EMA tracking and Euclidean displacement mapped to behavioral brackets (STATIC / LOW MOTION / ACTIVE MOTION).
- **Structured Telemetry Output** — ISO-8601-prefixed CSV and JSON event logs capturing only state transition events (no redundant same-state rows).
- **Full Visual Overlay Rendering** — Hand skeleton wireframe, bounding boxes, HUD telemetry panel, and interaction state indicators rendered to annotated MP4.
- **Custom Dataset Pipeline** — Frame extraction, CVAT/Roboflow annotation workflow, Albumentations augmentation config, and YOLOv8-Pose training package support.
- **Configurable via YAML** — EMA alpha, confidence thresholds, temporal hold frames, codec settings, and source path all externalized to config files.

---

## 🛠 Technology Stack

| Component | Technology | Version | Role |
|---|---|---|---|
| Language | Python | 3.10+ | Core runtime |
| Pose Estimation | MediaPipe Hands | Latest | 21-point 3D keypoint extraction |
| Object Detection | Ultralytics YOLOv8 | 8.x | Retail item bounding box regression |
| Computer Vision | OpenCV | 4.x | Frame I/O, annotation rendering, video I/O |
| Numerical Computation | NumPy | 1.24+ | Landmark tensor operations, coordinate math |
| Data Analytics | Pandas | 2.x | Telemetry log processing and tabular output |
| Deep Learning Runtime | PyTorch | 2.x | YOLOv8 inference backend |
| Data Augmentation | Albumentations | 1.x | Training dataset augmentation pipeline |
| Configuration | PyYAML | 6.x | Declarative runtime configuration |
| Serialization | JSON / CSV | stdlib | Structured event log output |

---

## 📁 Repository Structure

```
HOI_PIPELINE/
│
├── config/
│   └── global_config.yaml          # EMA alpha, temporal hold frames,
│                                   # confidence thresholds, codec settings
│
├── ingestion/
│   ├── video_loader.py             # OpenCV VideoCapture — BGR/RGB dual-path
│   │                               # frame allocation per frame
│   ├── frame_extractor.py          # Dataset sampler — every Nth frame → JPEG
│   └── stream_config.yaml          # Source path, target resolution,
│                                   # frame interval, output directories
│
├── streams/
│   ├── base_stream.py              # Abstract Base Class: process_frame, get_results
│   ├── hand_stream.py              # Stream A: MediaPipe Hands, EMA smoothing,
│   │                               # 21-keypoint extraction, temporal holdover
│   └── object_stream.py            # Stream B: YOLOv8 inference, confidence
│                                   # filtering, retail class whitelist
│
├── pipeline/
│   ├── fusion_engine.py            # HOI decision engine: de-normalization,
│   │                               # PIP test, IDLE/INTERACTING state machine
│   ├── motion_analyzer.py          # Palm centroid EMA, Euclidean displacement,
│   │                               # STATIC/LOW/ACTIVE classification
│   ├── interaction_logger.py       # Structured telemetry → CSV + JSON
│   └── run_pipeline.py             # Master entry point: frame loop, orchestration
│
├── renderer/
│   ├── canvas_painter.py           # State-free annotation: skeleton, boxes, HUD
│   └── video_writer.py             # cv2.VideoWriter: codec, dimensions, serialization
│
├── dataset/
│   ├── raw_frames/                 # JPEG frames for annotation
│   ├── annotations/                # CVAT / Roboflow YOLO keypoint exports
│   ├── yolo_pose_export/           # YOLOv8-Pose training package: train/val/test
│   │   └── data.yaml               # YOLO dataset descriptor
│   └── augmentation_config.yaml    # Albumentations augmentation pipeline
│
├── models/
│   ├── pretrained/                 # Upstream Ultralytics weights (read-only)
│   ├── finetuned/                  # Custom fine-tuned checkpoints
│   └── training_runs/              # Ultralytics artefacts: weights, loss curves
│
├── outputs/
│   ├── annotated_output.mp4        # Rendered video with full visual overlays
│   └── interaction_log_*.json/.csv # Timestamped HOI event logs
│
├── tests/
│   ├── test_fusion.py              # Fusion engine edge-case tests
│   └── test_analytics.py           # Telemetry and motion analytics validators
│
├── requirements.txt                # Pinned dependency manifest
└── README.md
```

---

## 🔄 End-to-End Pipeline Workflow

```
Step 1: Video Ingestion
  └── VideoLoader reads source CCTV footage
  └── Produces synchronized (frame_bgr, frame_rgb) pairs per frame

Step 2: Parallel Stream Inference
  ├── Stream A: MediaPipe Hands processes RGB frame
  │   └── Returns 21-point 3D keypoint tensor (normalized [0.0, 1.0])
  └── Stream B: YOLOv8 processes BGR frame
      └── Returns bounding boxes [x_min, y_min, x_max, y_max, class, conf]

Step 3: Coordinate Alignment
  └── FusionEngine de-normalizes MediaPipe landmarks → absolute pixel space
  └── Boundary clipping applied to all 21 landmarks

Step 4: Interaction Detection
  └── Point-in-Polygon test: Fingertip (ID 8) or Thumb Tip (ID 4)
      tested against every active object bounding box

Step 5: State Machine Evaluation
  └── Touch detected → INTERACTING (hold_counter = 3)
  └── Touch lost → Decrement hold_counter
  └── hold_counter = 0 → IDLE

Step 6: Motion Analysis
  └── Palm centroid computed from anchors (IDs 0, 5, 9, 13, 17)
  └── EMA-smoothed Euclidean displacement → STATIC / LOW / ACTIVE

Step 7: Telemetry Logging
  └── State transitions written to CSV + JSON (ISO-8601 prefix)

Step 8: Visual Rendering
  └── Skeleton wireframe, bounding boxes, HUD, state labels → MP4
```

---

## ⚙️ Installation

### Prerequisites

- Python 3.10 or higher
- `pip` and `venv`
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/jyothir-369/hoi_pipeline.git
cd hoi_pipeline
```

### 2. Create and Activate a Virtual Environment

```bash
python3 -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
```

### 3. Install Pinned Dependencies

```bash
pip install -r requirements.txt
```

### 4. Pre-create Required Directories

Several pipeline modules raise `FileNotFoundError` if target directories are absent. Run once after cloning:

```bash
mkdir -p models/pretrained \
          models/finetuned \
          models/training_runs \
          outputs \
          dataset/raw_frames \
          dataset/annotations \
          dataset/yolo_pose_export
```

### 5. Download Pretrained YOLO Weights

```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt'); YOLO('yolov8n-pose.pt')"
mv yolov8n.pt models/pretrained/
mv yolov8n-pose.pt models/pretrained/
```

> MediaPipe Hands weights are bundled with the `mediapipe` package and downloaded automatically on first run.

---

## 🔧 Configuration

### `ingestion/stream_config.yaml`

Primary pipeline source and resolution settings:

```yaml
stream:
  source_path: "/path/to/your/retail_footage.mp4"
  target_width: 1280
  target_height: 720
  frame_interval: 5          # Extract every 5th frame for dataset building
  output_dir: "outputs"
```

### `config/global_config.yaml`

Runtime tuning parameters for the inference and fusion layers:

```yaml
fusion:
  confidence_threshold: 0.45      # YOLOv8 detection confidence floor
  temporal_hold_frames: 3         # Frames to hold INTERACTING after touch loss

motion:
  ema_alpha: 0.3                  # EMA smoothing factor (0.0 = no update, 1.0 = raw)
  static_threshold_px: 3.0        # Below this → STATIC
  low_motion_threshold_px: 15.0   # Below this → LOW MOTION; above → ACTIVE MOTION

renderer:
  output_codec: "mp4v"
  output_filename: "annotated_output.mp4"
```

### `dataset/augmentation_config.yaml`

Albumentations augmentation pipeline for training dataset generation:

```yaml
augmentation:
  - MotionBlur: { blur_limit: 7 }
  - RandomShadow: {}
  - RandomBrightnessContrast: { brightness_limit: 0.2, contrast_limit: 0.2 }
  - HorizontalFlip: { p: 0.5 }
  - RandomCrop: { height: 640, width: 640 }
```

---

## 🚀 Usage

### Run the HOI Recognition Pipeline

```bash
python pipeline/run_pipeline.py
```

The pipeline will:
- Read video from the path in `ingestion/stream_config.yaml`
- Run dual-stream inference on every frame
- Log interaction state transitions to `outputs/`
- Print a terminal heartbeat summary every 50 frames
- Write the annotated output video and telemetry logs on completion

### Extract Raw Frames for Dataset Annotation

```bash
python ingestion/frame_extractor.py
```

Writes 95%-quality JPEGs to `dataset/raw_frames/`, sampled at the interval defined in `stream_config.yaml`. Import the extracted frames into CVAT or Roboflow for hand keypoint annotation.

### Fine-tune YOLOv8-Pose on Custom Data

After exporting annotated data to `dataset/yolo_pose_export/`:

```bash
from ultralytics import YOLO

model = YOLO("models/pretrained/yolov8n-pose.pt")
model.train(
    data="dataset/yolo_pose_export/data.yaml",
    epochs=50,
    imgsz=640,
    project="models/training_runs",
    name="hoi_pose_run1"
)
```

---

## 📊 Sample Input / Output

### Input

| Parameter | Value |
|---|---|
| Source format | H.264 / MP4 CCTV footage |
| Tested resolution | 1280 × 720 |
| Target environments | Retail mall aisles, product shelving areas |
| MediaPipe input | RGB frame (converted per frame) |
| YOLOv8 input | BGR frame (OpenCV native) |

### Output — Annotated Video (`outputs/annotated_output.mp4`)

- Hand skeleton wireframe with 21-point joint visualization
- Object bounding boxes color-coded by interaction state
- HUD panel: current state (IDLE / INTERACTING), motion class, frame count, palm centroid position
- State transition labels overlaid per detected hand

### Output — Interaction Event Log (`outputs/interaction_log_YYYYMMDD_HHMMSS.json`)

```json
[
  {
    "timestamp": "2025-01-15T14:32:07.412Z",
    "frame_id": 183,
    "event": "IDLE → INTERACTING",
    "hand_id": 0,
    "fingertip_px": [612, 341],
    "object_class": "bottle",
    "object_bbox": [589, 299, 674, 421],
    "motion_state": "LOW MOTION",
    "smoothed_displacement_px": 6.4
  },
  {
    "timestamp": "2025-01-15T14:32:09.881Z",
    "frame_id": 242,
    "event": "INTERACTING → IDLE",
    "hand_id": 0,
    "motion_state": "STATIC",
    "smoothed_displacement_px": 1.2
  }
]
```

### Output — CSV Event Log (`outputs/interaction_log_YYYYMMDD_HHMMSS.csv`)

```
timestamp,frame_id,event,hand_id,fingertip_px,object_class,motion_state,displacement_px
2025-01-15T14:32:07.412Z,183,IDLE → INTERACTING,0,"[612, 341]",bottle,LOW MOTION,6.4
2025-01-15T14:32:09.881Z,242,INTERACTING → IDLE,0,,, STATIC,1.2
```

> Logs capture only state transition events — never redundant same-state rows — minimizing telemetry storage footprint.

---

## 🧮 Core Decision Logic & Mathematical Concepts

### Linear Coordinate De-Normalization

MediaPipe outputs normalized landmark coordinates in `[0.0, 1.0]`. Before spatial comparison with YOLOv8's absolute pixel bounding boxes, all landmarks are projected into the shared pixel reference frame:

```
X_pixel = max(0, min(int(x_normalized × W), W - 1))
Y_pixel = max(0, min(int(y_normalized × H), H - 1))
```

Applied across all 21 landmarks per hand. Boundary clipping guarantees zero out-of-bounds indexing.

### Point-in-Polygon (PIP) Intersection Condition

Contact detection uses a strict conjunctive containment test over the Index Finger Tip (ID 8) and Thumb Tip (ID 4) against each bounding box `B_j`:

```
Interaction(B_j) = True
  IF  (x_min_j ≤ f_x,4 ≤ x_max_j) AND (y_min_j ≤ f_y,4 ≤ y_max_j)
  OR
      (x_min_j ≤ f_x,8 ≤ x_max_j) AND (y_min_j ≤ f_y,8 ≤ y_max_j)
```

A single intersection with either fingertip triggers INTERACTING. No probabilistic scoring is introduced.

### State Machine with Temporal Hold Window

```
ON TOUCH DETECTED:
    state = "INTERACTING"
    hold_counter = temporal_hold_frames   # default: 3

ON TOUCH LOST (each frame):
    hold_counter -= 1
    if hold_counter > 0: state = "INTERACTING"  # suppress flicker
    else:                state = "IDLE"          # clean transition
```

Requires 4 consecutive frames with zero touches to transition INTERACTING → IDLE, eliminating single-frame noise spikes.

### EMA Motion Velocity Classification

```
Palm Centroid:   cx = mean(X_0, X_5, X_9, X_13, X_17)
Displacement:    D_t = sqrt((cx_t - cx_{t-1})² + (cy_t - cy_{t-1})²)
EMA Smoothing:   S_t = (α × D_t) + ((1 - α) × S_{t-1})    [α = 0.3]
```

| State | Condition | Interpretation |
|---|---|---|
| STATIC | S_t < 3.0 px | Hand at rest; browsing or considering |
| LOW MOTION | 3.0 ≤ S_t ≤ 15.0 px | Deliberate reach or item repositioning |
| ACTIVE MOTION | S_t > 15.0 px | Fast grab, extension, or shelf sweep |

---

## ⚡ Performance & Scalability

| Metric | Value / Target |
|---|---|
| Target resolution | 1280 × 720 |
| Inference throughput | ~20–30 FPS (CPU); higher with CUDA |
| Temporal hold window | 3 frames (configurable) |
| EMA alpha | 0.3 (configurable) |
| Detection confidence floor | 0.45 (configurable) |
| Telemetry log growth | Transition-events only; sub-linear with interaction frequency |

### Scaling Considerations

- **GPU acceleration**: YOLOv8 inference benefits significantly from CUDA. Pass `device='cuda'` to the YOLO constructor for GPU-accelerated inference.
- **Multi-camera deployment**: The pipeline is designed as a single-stream processor. Multi-camera setups can be parallelized with Python `multiprocessing` or deployed as independent containerized instances per camera feed.
- **Model size trade-offs**: `yolov8n` (nano) is used for maximum throughput. Replace with `yolov8s` or `yolov8m` for improved detection precision at the cost of latency.
- **Custom fine-tuning**: The included dataset pipeline (frame extraction → annotation → Albumentations augmentation → YOLOv8-Pose training) supports domain-adaptation to specific retail environments.

---

## 🔬 Engineering Decisions & Challenges

### Challenge 1: Coordinate Space Mismatch
**Problem**: MediaPipe Hands outputs normalized `[0.0, 1.0]` landmarks; YOLOv8 outputs absolute pixel bounding boxes. Naive comparison produces entirely invalid intersection results.

**Decision**: Implemented a dedicated linear de-normalization pass with boundary clipping applied before every PIP test in the fusion engine. The de-normalization is recomputed from the live frame dimensions on every frame to handle resolution changes gracefully.

### Challenge 2: Flickering State Transitions
**Problem**: Brief hand occlusion events — shelf edges, item faces, motion blur — cause landmark dropout for 1–2 frames, generating spurious INTERACTING → IDLE → INTERACTING oscillations in the event log.

**Decision**: A 3-frame temporal hold window in the state machine delays the INTERACTING → IDLE transition by 4 frames (1 touch-loss frame + 3 hold frames). Configurable via `temporal_hold_frames` in global config.

### Challenge 3: Palm Centroid Instability
**Problem**: Using raw fingertip positions for motion velocity tracking produces erratic displacement values during finger articulation, making behavioral classification unreliable.

**Decision**: Motion tracking anchors on five structurally stable skeletal joints (wrist root + four metacarpal bases) with minimal relative displacement during articulation. EMA smoothing (α = 0.3) further suppresses jitter.

### Challenge 4: Two-Color-Space Requirement
**Problem**: MediaPipe Hands requires RGB input; OpenCV's VideoCapture yields BGR natively. Converting in-place inside a hot loop is wasteful and error-prone.

**Decision**: `VideoLoader` performs a single per-frame `cv2.cvtColor` call and yields a `(frame_bgr, frame_rgb)` tuple, ensuring each stream receives its required color space with zero additional conversion cost in downstream modules.

---

## 🚧 Future Improvements

- **Multi-person tracking**: Integrate ByteTrack or BoT-SORT to maintain stable hand identity across frames with multiple simultaneous customers.
- **Custom YOLOv8-Pose fine-tuning**: Fine-tune the pose model on retail-annotated hand keypoint data to improve accuracy under shelf-edge occlusion.
- **Dwell time analytics**: Extend the telemetry logger to compute per-object interaction dwell time (interaction start → end duration in seconds).
- **Alert and anomaly detection**: Add a downstream rule engine that fires configurable alerts when interaction patterns deviate from baseline (e.g., extended dwell with no purchase scan).
- **GPU-optimized deployment**: Package the pipeline as a TensorRT-optimized container for deployment on edge hardware (NVIDIA Jetson) at camera nodes.
- **Dashboard integration**: Stream JSON telemetry to a WebSocket endpoint for live BI dashboard visualization.
- **3D depth-aware interaction**: Incorporate depth camera input (Intel RealSense) to improve spatial precision in frontal occlusion scenarios.

---

## 🧪 Testing

The `tests/` directory contains unit and integration tests covering the core computational layers.

### Run All Tests

```bash
python -m pytest tests/ -v
```

### Test Coverage

| Test File | Scope |
|---|---|
| `test_fusion.py` | FusionEngine: PIP correctness, edge cases (fingertip on bbox boundary), coordinate de-normalization accuracy, state machine hold-window transitions |
| `test_analytics.py` | MotionAnalyzer: EMA convergence, centroid stability under articulation, velocity bracket boundary conditions |

### Adding Tests

Follow the existing patterns in `tests/test_fusion.py`. All stream and fusion components should be instantiated with mock frame tensors (NumPy arrays) rather than live video sources to ensure test determinism and CI compatibility.

---

## 📄 Resume Highlights

This project demonstrates practical proficiency in the following areas, directly relevant to Machine Learning Engineer, Computer Vision Engineer, and AI Engineer roles:

| Skill Domain | Demonstrated Capability |
|---|---|
| **Computer Vision** | Real-time frame processing with OpenCV; dual color-space pipeline management; bounding box regression and filtering |
| **Human Pose Estimation** | MediaPipe Hands integration; 21-point 3D keypoint extraction; skeletal anchor selection for motion stability |
| **Object Detection** | YOLOv8 inference pipeline; anchor-free detection head; confidence thresholding and class whitelist filtering |
| **System Architecture** | Two-stream decoupled design; abstract base class interface contract; layered separation of ingestion, inference, fusion, rendering, and telemetry |
| **Signal Processing** | Exponential Moving Average (EMA) filter design; Euclidean displacement tracking; velocity state classification |
| **Geometric Algorithms** | Linear coordinate de-normalization; Point-in-Polygon intersection test; boundary clipping |
| **State Machine Design** | Deterministic IDLE/INTERACTING state machine; temporal hold-window flicker suppression |
| **MLOps & Dataset Pipeline** | Frame extraction; CVAT/Roboflow annotation workflow; Albumentations augmentation; YOLOv8-Pose fine-tuning setup |
| **Structured Logging & Analytics** | ISO-8601 event log design; CSV and JSON telemetry output; transition-event-only logging pattern |
| **Software Engineering** | Abstract base class design; YAML-driven configuration; modular monorepo layout; pinned dependency manifest |

---

## 💡 Key Learnings

- **Decoupling inference streams by their color space requirement** avoids silent conversion bugs and makes each stream independently testable against known-good frame tensors.
- **Temporal hold windows are essential in video state machines**: A 1–2 frame flicker suppression is insufficient in CCTV contexts with compression artifacts; 3–4 frames is the practical minimum.
- **Palm centroid stability matters more than fingertip precision for velocity tracking**: Fingertip articulation introduces noise an order of magnitude larger than hand translation — anchoring on metacarpal bases produces far more reliable behavioral signals.
- **Transition-only event logging scales better than per-frame logging** in video analytics: a 30-minute retail session at 25 FPS produces 45,000 frames; logging only state transitions reduces telemetry volume by 99%+ in low-activity scenes.
- **Coordinate space mismatches are silent failures**: They produce no runtime exceptions but completely invalid intersection results — defensive de-normalization with explicit clipping should be non-negotiable.

---

## 📜 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for full terms.

---

## 👤 Author

<table>
  <tr>
    <td align="center">
      <strong>Jyothir Raghavalu Bhogi</strong><br/>
      AI/ML Engineer · Computer Vision Practitioner<br/><br/>
      <a href="https://github.com/jyothir-369">
        <img src="https://img.shields.io/badge/GitHub-jyothir--369-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/>
      </a>
      <br/>
      <a href="https://www.linkedin.com/in/bhogi-jyothir-raghavalu/">
        <img src="https://img.shields.io/badge/LinkedIn-Jyothir%20Raghavalu%20Bhogi-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"/>
      </a>
    </td>
  </tr>
</table>

---

<div align="center">

*HOI Recognition Pipeline · Production Baseline v1.0*
*Real-Time Computer Vision · Retail Surveillance · Behavioral Analytics*

</div>
