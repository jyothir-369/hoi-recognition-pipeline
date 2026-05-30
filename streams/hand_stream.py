# ============================================================================
# streams/hand_stream.py
# HOI Recognition Pipeline — Real-Time Hand Perception Engine
#
# Author  : Senior Computer Vision Engineer (MediaPipe / Hand Tracking)
# Version : 2.0 — Production Stable
#
# Audit & Fixes applied in this version
# ──────────────────────────────────────
#   FIX-1   Output format contract violation — CRITICAL (breaks entire pipeline).
#           The original process() returned a dict-wrapper:
#               {"hand_count": n, "hands": [...], "raw_results": mp_obj}
#           AND stored each landmark as {"id":n, "x":f, "y":f, "z":f}.
#           The canonical contract required by run_pipeline.py, fusion_engine.py,
#           and motion_analyzer.py is a plain LIST of hand dicts, with landmarks
#           stored as a dict keyed by int with tuple pixel values:
#               [{"hand_index": int, "landmarks": {0:(x,y), 1:(x,y), …}}, …]
#           Every downstream consumer breaks silently if this format is wrong.
#           The entire output layer is rebuilt to the canonical spec.
#
#   FIX-2   Landmark coordinates were left NORMALISED [0.0, 1.0].
#           The original stored raw MediaPipe floats (landmark.x, landmark.y)
#           without converting to pixel space. motion_analyzer.py and
#           fusion_engine.py both assume pixel coordinates for centroid and
#           distance calculations. All landmarks are now denormalised:
#               x_px = int(landmark.x * frame_width)
#               y_px = int(landmark.y * frame_height)
#
#   FIX-3   hand_index key was missing from each hand dict.
#           The original hand profile dict had no "hand_index" key at all —
#           only "landmarks", "palm_points", "fingertips". Both fusion_engine.py
#           and motion_analyzer.py call hand.get("hand_index") and would
#           silently default to 0 for every hand, corrupting multi-hand logic.
#
#   FIX-4   Frame dimension extraction was absent.
#           Denormalisation requires the frame's actual pixel dimensions.
#           These are now extracted from frame.shape once per process() call
#           and used for all 21 landmarks per hand.
#
#   FIX-5   Empty/invalid frame guard returned a dict instead of [].
#           run_pipeline.py and _run_motion_analysis() expect [] on failure,
#           not a dict. Both early-return paths and the exception handler now
#           return [].
#
#   FIX-6   raw_results (MediaPipe object) was included in public output.
#           Passing a live MediaPipe result object downstream creates an
#           implicit dependency on MediaPipe internals in fusion_engine and
#           motion_analyzer. Removed from the returned structure entirely.
#           It is available via self._last_raw_results for debugging if needed.
#
#   FIX-7   Per-landmark exception isolation added.
#           A corrupted landmark value must not abort all 21 landmarks or all
#           remaining hands. Each landmark extraction is individually guarded.
#
#   FIX-8   RGB conversion on write-protected frames.
#           cv2.cvtColor() can raise on read-only numpy arrays. The frame is
#           explicitly checked and a copy made only when necessary, avoiding
#           an unnecessary allocation on normal mutable frames.
#
#   FIX-9   MediaPipe initialisation failure handling added.
#           If mp.solutions.hands.Hands() raises (e.g. missing model file),
#           self.hands is set to None and process() returns [] gracefully
#           instead of crashing at import time.
#
#   FIX-10  __del__ reliability — hands.close() may not exist in all
#           MediaPipe versions. Guarded with hasattr() before calling.
# ============================================================================
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp

logger = logging.getLogger("HOI.HandStream")

# ---------------------------------------------------------------------------
# Landmark index reference constants
# ---------------------------------------------------------------------------
# Palm anchor IDs — used by MotionAnalyzer for centroid estimation
_PALM_ANCHOR_IDS:   Tuple[int, ...] = (0, 1, 5, 9, 13, 17)
# Fingertip IDs — used by FusionEngine for contact/proximity tests
_FINGERTIP_IDS:     Tuple[int, ...] = (4, 8, 12, 16, 20)
# Total MediaPipe hand landmark count
_TOTAL_LANDMARKS:   int             = 21


class HandStream:
    """
    Production-grade real-time hand perception engine using MediaPipe Hands.

    Responsibilities
    ────────────────
    • Detect up to N hands per frame via MediaPipe's two-stage SSD pipeline.
    • Denormalise all 21 keypoint coordinates from [0,1] → absolute pixels.
    • Return a clean list of hand dicts conforming to the pipeline's canonical
      output contract consumed by FusionEngine and MotionAnalyzer.

    Canonical output contract
    ─────────────────────────
    process(frame) → List[Dict]

    [
        {
            "hand_index" : int,                     ← unique per-hand index
            "landmarks"  : {                        ← dict keyed by int (0–20)
                0:  (x_px: int, y_px: int),         ← wrist
                1:  (x_px, y_px),                   ← thumb CMC
                …
                20: (x_px, y_px),                   ← pinky tip
            },
            "handedness" : "Left" | "Right" | "Unknown"
        },
        …
    ]

    Returns [] when:
    • frame is None / empty
    • no hands detected
    • MediaPipe raises an exception
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or {}

        self._min_detection_confidence: float = float(cfg.get("min_detection_confidence", 0.5))
        self._min_tracking_confidence:  float = float(cfg.get("min_tracking_confidence",  0.5))
        self._max_num_hands:            int   = int(cfg.get("max_num_hands", 2))

        self.mp_hands = mp.solutions.hands
        self.mp_draw  = mp.solutions.drawing_utils

        # FIX-9: wrap initialisation so a missing model file doesn't crash startup
        self.hands: Optional[mp.solutions.hands.Hands] = None
        self._last_raw_results: Any = None  # debug only; not exposed in output

        try:
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=self._max_num_hands,
                model_complexity=1,
                min_detection_confidence=self._min_detection_confidence,
                min_tracking_confidence=self._min_tracking_confidence,
            )
            logger.info(
                "[HandStream] MediaPipe Hands initialised | "
                f"max_hands={self._max_num_hands} | "
                f"det_conf={self._min_detection_confidence} | "
                f"track_conf={self._min_tracking_confidence}"
            )
        except Exception as exc:
            logger.critical(
                f"[HandStream] MediaPipe Hands initialisation FAILED: {exc}. "
                "process() will return [] for all frames.",
                exc_info=True,
            )
            self.hands = None

    # ================================================================
    # Public inference API
    # ================================================================

    def process(self, frame: Any) -> List[Dict[str, Any]]:
        """
        Run hand landmark detection on a single BGR frame.

        Parameters
        ──────────
        frame : np.ndarray
            BGR frame from VideoLoader (H × W × 3, uint8).

        Returns
        ───────
        List of hand dicts in the canonical pipeline format (see class docstring).
        Returns [] on any failure — never raises.
        """
        # ── FIX-5: frame validation — return [] not a dict ────────────────
        if frame is None:
            logger.debug("[HandStream] process() received None frame.")
            return []

        if not isinstance(frame, np.ndarray) or frame.size == 0:
            logger.debug("[HandStream] process() received invalid/empty frame.")
            return []

        if frame.ndim < 2:
            logger.debug("[HandStream] process() received frame with invalid dimensions.")
            return []

        # ── FIX-9: model not available ────────────────────────────────────
        if self.hands is None:
            logger.debug("[HandStream] MediaPipe not initialised — returning [].")
            return []

        # ── FIX-4: extract frame dimensions once ─────────────────────────
        frame_height: int = frame.shape[0]
        frame_width:  int = frame.shape[1]

        # ── FIX-8: BGR → RGB without mutating the original frame ──────────
        try:
            if not frame.flags["WRITEABLE"]:
                frame = frame.copy()
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Mark read-only to prevent accidental MediaPipe mutations
            rgb_frame.flags.writeable = False
        except Exception as exc:
            logger.error(f"[HandStream] BGR→RGB conversion failed: {exc}")
            return []

        # ── MediaPipe inference ───────────────────────────────────────────
        try:
            results = self.hands.process(rgb_frame)
            self._last_raw_results = results  # FIX-6: stored privately, not returned
        except Exception as exc:
            logger.error(f"[HandStream] MediaPipe inference failed: {exc}", exc_info=False)
            return []

        # ── No hands detected ─────────────────────────────────────────────
        if not results.multi_hand_landmarks:
            return []

        # ── Parse each detected hand ──────────────────────────────────────
        output: List[Dict[str, Any]] = []

        handedness_list = results.multi_handedness or []

        for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            try:
                parsed = self._parse_hand(
                    hand_idx       = hand_idx,
                    hand_landmarks = hand_landmarks,
                    frame_width    = frame_width,
                    frame_height   = frame_height,
                    handedness_list = handedness_list,
                )
                if parsed is not None:
                    output.append(parsed)
            except Exception as exc:
                logger.error(
                    f"[HandStream] Failed to parse hand {hand_idx}: {exc}",
                    exc_info=False,
                )
                # Continue with remaining hands

        return output

    # ================================================================
    # Internal landmark parsing
    # ================================================================

    def _parse_hand(
        self,
        hand_idx:        int,
        hand_landmarks:  Any,
        frame_width:     int,
        frame_height:    int,
        handedness_list: List[Any],
    ) -> Optional[Dict[str, Any]]:
        """
        Convert a single MediaPipe HandLandmarks object into the canonical
        pipeline hand dict.

        FIX-1: output uses {int: (x_px, y_px)} landmark dict, not list-of-dicts.
        FIX-2: coordinates are denormalised to pixel space.
        FIX-3: hand_index key is explicitly set.
        FIX-7: per-landmark exception isolation.

        Returns None if no valid landmarks could be extracted.
        """
        landmarks_dict: Dict[int, Tuple[int, int]] = {}

        for lm_id, landmark in enumerate(hand_landmarks.landmark):
            try:
                # FIX-2: denormalise [0,1] → pixel space
                x_px = int(landmark.x * frame_width)
                y_px = int(landmark.y * frame_height)

                # Clamp to frame boundaries to prevent out-of-bounds coordinates
                x_px = max(0, min(x_px, frame_width  - 1))
                y_px = max(0, min(y_px, frame_height - 1))

                landmarks_dict[lm_id] = (x_px, y_px)

            except Exception as exc:
                logger.debug(
                    f"[HandStream] Skipping malformed landmark {lm_id} "
                    f"on hand {hand_idx}: {exc}"
                )
                # FIX-7: skip this landmark; do not abort the hand

        if not landmarks_dict:
            logger.warning(f"[HandStream] Hand {hand_idx} yielded zero valid landmarks — skipping.")
            return None

        # ── Handedness label ──────────────────────────────────────────────
        handedness = "Unknown"
        try:
            if hand_idx < len(handedness_list):
                handedness = handedness_list[hand_idx].classification[0].label
        except Exception:
            pass

        # ── FIX-1 & FIX-3: canonical output dict ─────────────────────────
        return {
            "hand_index":  hand_idx,         # ← required by FusionEngine + MotionAnalyzer
            "landmarks":   landmarks_dict,   # ← {int: (x_px, y_px)} — canonical spec
            "handedness":  handedness,       # ← "Left" | "Right" | "Unknown"
        }

    # ================================================================
    # Static utility — kept for callers that use it directly
    # ================================================================

    @staticmethod
    def get_pixel_coordinates(
        landmark:     Dict[str, float],
        frame_width:  int,
        frame_height: int,
    ) -> Tuple[int, int]:
        """
        Convert a single normalised landmark dict {"x": float, "y": float}
        to absolute pixel coordinates.

        Retained for backward-compat with any external caller.
        Not used internally — internal code uses _parse_hand() directly.
        """
        x_px = int(landmark["x"] * frame_width)
        y_px = int(landmark["y"] * frame_height)
        return x_px, y_px

    # ================================================================
    # Context manager support
    # ================================================================

    def __enter__(self) -> "HandStream":
        return self

    def __exit__(
        self,
        exc_type:  Optional[type],
        exc_val:   Optional[BaseException],
        exc_tb:    Optional[object],
    ) -> None:
        self._close()

    # ================================================================
    # Resource cleanup
    # ================================================================

    def _close(self) -> None:
        """Release MediaPipe resources safely."""
        if self.hands is not None:
            try:
                # FIX-10: not all MediaPipe versions expose .close()
                if hasattr(self.hands, "close"):
                    self.hands.close()
                logger.info("[HandStream] MediaPipe Hands resources released.")
            except Exception as exc:
                logger.debug(f"[HandStream] hands.close() raised (non-fatal): {exc}")
            finally:
                self.hands = None

    def __del__(self) -> None:
        """Ensure resources are released on garbage collection."""
        self._close()