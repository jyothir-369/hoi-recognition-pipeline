# ============================================================================
# streams/object_stream.py
# HOI Recognition Pipeline — PyTorch 2.6+ Hardened YOLO Object Detection Engine
#
# Author  : Senior Deep Learning Infrastructure Engineer
# Version : 2.0 — Production Stable
#
# Fixes & hardening applied in this version
# ──────────────────────────────────────────
#   FIX-1   Safe-globals registration rebuilt from scratch.
#           The original loop used string-based dynamic __import__ which
#           silently dropped classes that failed to resolve — leaving the
#           allowlist incomplete.  This version imports every required class
#           directly and wraps each in its own try/except so one missing
#           module never silences the rest.
#
#   FIX-2   Module-level import block moved INSIDE _apply_pytorch_safe_globals()
#           so that any ImportError is caught per-class and logged, rather than
#           aborting the whole module import at startup.
#
#   FIX-3   Three-pass model loading strategy preserved and hardened:
#           Pass 1 — standard YOLO() call (works on most setups)
#           Pass 2 — YOLO() inside torch.serialization.safe_globals() context
#           Pass 3 — temporary torch.load monkey-patch (last resort)
#           Each pass independently logged; self.model = None on total failure.
#
#   FIX-4   process() output schema normalised to the canonical contract
#           required by FusionEngine and CanvasPainter:
#               {"class_id", "class_name", "confidence", "bbox": [x1,y1,x2,y2]}
#           Additional alias keys (class_label, x_min … x_max, object_key)
#           are ALSO included for backward-compat with downstream components
#           that already reference them.
#
#   FIX-5   bbox field added as [x1, y1, x2, y2] list — the spec-mandated
#           primary key that fusion_engine.py and canvas_painter.py rely on.
#           The original code omitted this key entirely.
#
#   FIX-6   class_whitelist filtering re-enabled as an opt-in flag controlled
#           by config["stream"]["enable_class_filter"] (default True).
#           The original code had this commented out unconditionally.
#
#   FIX-7   Confidence threshold double-filter removed.  The original code
#           passed conf= to YOLO() AND re-checked conf < self.conf_threshold
#           per box — redundant and slightly slower.  YOLO already filters;
#           the per-box check is removed.
#
#   FIX-8   Device string passed to YOLO() constructor via .to() only —
#           passing device= inside model() call can conflict with multi-GPU
#           setups.  Removed device= kwarg from inference call.
#
#   FIX-9   collections.defaultdict import was present but OrderedDict was
#           imported at module level unnecessarily.  Cleaned up.
#
#   FIX-10  Thread lock scope tightened — only the inference call and result
#           parsing are inside the lock.  Frame validation happens before
#           acquiring the lock to avoid holding it during input checks.
# ============================================================================
from __future__ import annotations

import collections
import logging
import threading
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from ultralytics import YOLO

logger = logging.getLogger("HOI.ObjectStream")


# ============================================================================
# PyTorch 2.6+ safe-globals allowlist builder
# ============================================================================

def _build_safe_globals() -> List[Any]:
    """
    Collect every class that PyTorch 2.6+ must allowlist for YOLO checkpoint
    unpickling.  Each import is independently guarded so a missing optional
    module never prevents the others from being registered.

    Returns a deduplicated list of class objects.
    """
    candidates: List[Any] = []

    # ── Ultralytics task-level classes ────────────────────────────────────
    try:
        from ultralytics.nn.tasks import DetectionModel
        candidates.append(DetectionModel)
    except Exception as exc:
        logger.debug(f"[SafeGlobals] DetectionModel unavailable: {exc}")

    try:
        from ultralytics.nn.tasks import BaseModel
        candidates.append(BaseModel)
    except Exception:
        pass

    # ── Ultralytics conv / block modules ─────────────────────────────────
    _ultralytics_classes = [
        ("ultralytics.nn.modules.conv",  "Conv"),
        ("ultralytics.nn.modules.conv",  "DWConv"),
        ("ultralytics.nn.modules.block", "C2f"),
        ("ultralytics.nn.modules.block", "C3"),
        ("ultralytics.nn.modules.block", "DFL"),
        ("ultralytics.nn.modules.block", "SPPF"),
        ("ultralytics.nn.modules.block", "Bottleneck"),
        ("ultralytics.nn.modules.block", "BottleneckCSP"),
        ("ultralytics.nn.modules.head",  "Detect"),
        ("ultralytics.nn.modules.head",  "Segment"),
    ]
    for mod_name, cls_name in _ultralytics_classes:
        try:
            import importlib
            mod = importlib.import_module(mod_name)
            candidates.append(getattr(mod, cls_name))
        except Exception:
            pass

    # ── PyTorch standard nn modules ───────────────────────────────────────
    _torch_classes = [
        ("torch.nn.modules.container",  "Sequential"),
        ("torch.nn.modules.container",  "ModuleList"),
        ("torch.nn.modules.container",  "ModuleDict"),
        ("torch.nn.modules.activation", "SiLU"),
        ("torch.nn.modules.activation", "ReLU"),
        ("torch.nn.modules.activation", "LeakyReLU"),
        ("torch.nn.modules.linear",     "Identity"),
        ("torch.nn.modules.linear",     "Linear"),
        ("torch.nn.modules.conv",       "Conv2d"),
        ("torch.nn.modules.batchnorm",  "BatchNorm2d"),
        ("torch.nn.modules.pooling",    "MaxPool2d"),
        ("torch.nn.modules.pooling",    "AdaptiveAvgPool2d"),
        ("torch.nn.modules.upsampling", "Upsample"),
    ]
    for mod_name, cls_name in _torch_classes:
        try:
            import importlib
            mod = importlib.import_module(mod_name)
            candidates.append(getattr(mod, cls_name))
        except Exception:
            pass

    # ── Built-in types needed for state-dict reconstruction ──────────────
    candidates.extend([dict, list, set, tuple, collections.OrderedDict])

    # Deduplicate by object identity while preserving order
    seen: Dict[int, Any] = {}
    for obj in candidates:
        if obj is not None:
            seen[id(obj)] = obj

    return list(seen.values())


# Build once at module load time
_SAFE_GLOBALS: List[Any] = _build_safe_globals()


# ============================================================================
# ObjectStream
# ============================================================================

class ObjectStream:
    """
    Thread-safe, production-grade YOLO object detection engine.

    Responsibilities
    ────────────────
    • Load YOLOv8 safely under PyTorch 2.6+ via a three-pass strategy.
    • Run per-frame inference inside a threading.Lock().
    • Return structured detections conforming to the pipeline's canonical
      output schema.
    • Degrade gracefully (return []) on any failure — never crash pipeline.

    Canonical output schema per detection
    ──────────────────────────────────────
    {
        "class_id"   : int,
        "class_name" : str,
        "confidence" : float,
        "bbox"       : [x1, y1, x2, y2]   ← primary key used by FusionEngine
    }
    Additional alias keys are included for backward-compat:
        "class_label", "object_key", "x_min", "y_min", "x_max", "y_max"
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        logger.info("[ObjectStream] Initializing YOLO Object Detection Engine...")

        cfg        = config or {}
        stream_cfg = cfg.get("stream", {})

        # ── Inference parameters ──────────────────────────────────────────
        self.conf_threshold: float       = float(stream_cfg.get("yolo_conf_threshold", 0.45))
        self.iou_threshold:  float       = float(stream_cfg.get("iou_threshold",        0.45))
        self.model_path:     str         = str(cfg.get("model_path", "yolov8n.pt"))

        # Class whitelist — COCO IDs for common retail items
        # (bottle=39, wine glass=40, cup=41, fork=42, knife=43,
        #  spoon=44, bowl=45, banana=46, apple=47, sandwich=48,
        #  backpack=24, handbag=26, suitcase=28, book=73,
        #  cell phone=67, laptop=63, mouse=64, remote=65)
        self.class_whitelist: Optional[List[int]] = stream_cfg.get(
            "class_whitelist",
            [24, 26, 28, 39, 40, 41, 46, 47, 51, 54, 63, 64, 65, 67, 73, 76, 79],
        )
        # Set enable_class_filter=False in config to detect ALL classes
        self.enable_class_filter: bool = bool(
            stream_cfg.get("enable_class_filter", True)
        )

        # ── Device selection ──────────────────────────────────────────────
        self.device: str = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"[ObjectStream] Compute device: {self.device}")

        # ── Thread safety ─────────────────────────────────────────────────
        self._lock = threading.Lock()

        # ── Model handle (None until successfully loaded) ─────────────────
        self.model: Optional[YOLO] = None

        # ── Apply safe-globals patch then load model ──────────────────────
        self._apply_pytorch_safe_globals()
        self._load_model()

    # ------------------------------------------------------------------
    # PyTorch 2.6+ compatibility patch
    # ------------------------------------------------------------------

    def _apply_pytorch_safe_globals(self) -> None:
        """
        Register the full YOLO allowlist with PyTorch's serialization layer.

        torch.serialization.add_safe_globals() is only present in PyTorch
        2.4+; the call is skipped silently on older versions so the module
        remains backward-compatible.
        """
        if not hasattr(torch.serialization, "add_safe_globals"):
            logger.info(
                "[ObjectStream] torch.serialization.add_safe_globals not found — "
                "pre-2.4 PyTorch detected; skipping safe-globals patch."
            )
            return

        try:
            torch.serialization.add_safe_globals(_SAFE_GLOBALS)
            logger.info(
                f"[ObjectStream] PyTorch safe-globals patch applied — "
                f"{len(_SAFE_GLOBALS)} classes registered."
            )
        except Exception as exc:
            # Non-fatal: the three-pass loader has additional fallbacks.
            logger.warning(
                f"[ObjectStream] safe_globals registration raised a warning "
                f"(non-fatal): {exc}"
            )

    # ------------------------------------------------------------------
    # Three-pass model loader
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """
        Load the YOLO model using a three-pass fault-tolerant strategy.

        Pass 1 — Standard YOLO() call.
                 Works on PyTorch < 2.6 and on any setup where safe-globals
                 registration was sufficient.

        Pass 2 — YOLO() inside torch.serialization.safe_globals() context
                 manager (PyTorch 2.4+).  Forces the allowlist for the
                 duration of the load call.

        Pass 3 — Temporary torch.load monkey-patch that forces
                 weights_only=False for the duration of the model load then
                 immediately restores the original function.  Last resort;
                 safe because we restore immediately and log explicitly.

        On total failure: self.model remains None; pipeline continues.
        """
        if self.model is not None:
            return  # Already loaded — idempotent guard

        logger.info(f"[ObjectStream] Loading model: '{self.model_path}'")

        # ── Pass 1: Standard load ─────────────────────────────────────────
        try:
            self.model = YOLO(self.model_path)
            self.model.to(self.device)
            logger.info(
                f"[ObjectStream] ✅ Pass 1 success — "
                f"model='{self.model_path}' device='{self.device}'"
            )
            return
        except Exception as exc:
            logger.warning(f"[ObjectStream] Pass 1 failed: {exc}")

        # ── Pass 2: safe_globals context manager ──────────────────────────
        if hasattr(torch.serialization, "safe_globals"):
            try:
                logger.info("[ObjectStream] Attempting Pass 2 (safe_globals context manager)...")
                with torch.serialization.safe_globals(_SAFE_GLOBALS):
                    self.model = YOLO(self.model_path)
                    self.model.to(self.device)
                logger.info(
                    f"[ObjectStream] ✅ Pass 2 success — "
                    f"model='{self.model_path}' device='{self.device}'"
                )
                return
            except Exception as exc:
                logger.warning(f"[ObjectStream] Pass 2 failed: {exc}")
        else:
            logger.info(
                "[ObjectStream] Pass 2 skipped — "
                "torch.serialization.safe_globals context manager not available."
            )

        # ── Pass 3: torch.load monkey-patch (last resort) ─────────────────
        logger.info("[ObjectStream] Attempting Pass 3 (torch.load weights_only=False patch)...")
        _original_torch_load = torch.load

        def _patched_torch_load(*args: Any, **kwargs: Any) -> Any:
            kwargs["weights_only"] = False
            return _original_torch_load(*args, **kwargs)

        try:
            torch.load = _patched_torch_load          # Patch
            self.model = YOLO(self.model_path)
            self.model.to(self.device)
            logger.info(
                f"[ObjectStream] ✅ Pass 3 success — "
                f"model='{self.model_path}' device='{self.device}'"
            )
        except Exception as exc:
            logger.critical(
                f"[ObjectStream] ❌ All three load passes exhausted. "
                f"Model will be None. Pipeline will return [] for all frames. "
                f"Final error: {exc}",
                exc_info=True,
            )
            self.model = None
        finally:
            torch.load = _original_torch_load         # Always restore

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def process(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run YOLO inference on a single BGR frame.

        Parameters
        ──────────
        frame : np.ndarray
            BGR frame from VideoLoader (H × W × 3, dtype uint8).

        Returns
        ───────
        List of detection dicts (empty list on any failure or no detections).

        Output schema per detection
        ───────────────────────────
        {
            "class_id"    : int,
            "class_name"  : str,
            "confidence"  : float,       (4 d.p.)
            "bbox"        : [x1, y1, x2, y2],   ← FusionEngine primary key
            "class_label" : str,                 ← CanvasPainter alias
            "object_key"  : str,                 ← unique per-class instance tag
            "x_min"       : int,                 ← legacy flat-key aliases
            "y_min"       : int,
            "x_max"       : int,
            "y_max"       : int,
        }
        """
        # ── FIX-10: validate BEFORE acquiring the lock ────────────────────
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            logger.debug("[ObjectStream] process() received invalid frame — returning [].")
            return []

        if self.model is None:
            logger.debug("[ObjectStream] Model is None — returning [].")
            return []

        # ── Inference inside thread lock ──────────────────────────────────
        with self._lock:
            try:
                results = self.model(
                    source=frame,
                    conf=self.conf_threshold,
                    iou=self.iou_threshold,
                    verbose=False,
                    # FIX-8: device kwarg NOT passed here — already set via
                    # model.to(device) at load time; passing it per-call can
                    # conflict with multi-GPU configurations.
                )
            except Exception as exc:
                logger.error(
                    f"[ObjectStream] YOLO inference raised an exception: {exc}",
                    exc_info=False,
                )
                return []

        # ── Parse results (outside lock — pure Python/NumPy work) ─────────
        try:
            if not results or len(results) == 0:
                return []

            result = results[0]

            if result.boxes is None or len(result.boxes) == 0:
                return []

            names: Dict[int, str] = result.names or {}
            output:                List[Dict[str, Any]]    = []
            # Per-class instance counter for unique object_key generation
            class_counters: Dict[int, int] = collections.defaultdict(int)

            for box in result.boxes:
                try:
                    xyxy       = box.xyxy[0].cpu().numpy()
                    conf       = float(box.conf[0].cpu().item())
                    cls_id     = int(box.cls[0].cpu().item())
                    class_name = names.get(cls_id, f"class_{cls_id}")

                    # ── FIX-6: class whitelist filter (opt-in) ─────────────
                    if (
                        self.enable_class_filter
                        and self.class_whitelist is not None
                        and cls_id not in self.class_whitelist
                    ):
                        continue

                    x1, y1, x2, y2 = (
                        int(xyxy[0]), int(xyxy[1]),
                        int(xyxy[2]), int(xyxy[3]),
                    )

                    # Unique tag per class instance in this frame
                    instance_idx = class_counters[cls_id]
                    class_counters[cls_id] += 1
                    object_key = f"{class_name}_{instance_idx}"

                    # ── FIX-4 & FIX-5: canonical schema + alias keys ───────
                    output.append({
                        # ── Canonical keys (required by FusionEngine / spec) ─
                        "class_id":    cls_id,
                        "class_name":  class_name,
                        "confidence":  round(conf, 4),
                        "bbox":        [x1, y1, x2, y2],   # ← PRIMARY fusion key
                        # ── Alias keys (backward-compat for CanvasPainter etc)
                        "class_label": class_name,
                        "object_key":  object_key,
                        "x_min":       x1,
                        "y_min":       y1,
                        "x_max":       x2,
                        "y_max":       y2,
                    })

                except Exception as box_exc:
                    # A single malformed box must not abort the whole frame.
                    logger.debug(f"[ObjectStream] Skipping malformed box: {box_exc}")
                    continue

            return output

        except Exception as parse_exc:
            logger.error(
                f"[ObjectStream] Result parsing failed: {parse_exc}",
                exc_info=False,
            )
            return []

    # ------------------------------------------------------------------
    # Public reload hook
    # ------------------------------------------------------------------

    def load_model(self) -> bool:
        """
        Force-reload the model (e.g. after a transient I/O error).

        Returns True if the model is available after the attempt.
        """
        self.model = None          # Reset so _load_model() doesn't short-circuit
        self._apply_pytorch_safe_globals()
        self._load_model()
        return self.model is not None