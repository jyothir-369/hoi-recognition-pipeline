# ============================================================================
# pipeline/motion_analyzer.py
# HOI Recognition Pipeline — Temporal Motion Analytics Engine
#
# Author  : Senior Temporal Computer Vision Engineer
# Version : 2.0 — Production Stable
#
# Audit & Fixes applied in this version
# ──────────────────────────────────────
#   FIX-1   calculate_palm_centroid() aborted on ANY missing anchor.
#           The original required all 5 anchors (0,5,9,13,17) to be present
#           and returned None if even one was absent — causing "STATIC" + None
#           on any partial detection (e.g. occluded wrist). The new logic
#           computes centroid from WHATEVER subset of anchors is available,
#           requiring only a minimum of 2 valid points. This preserves
#           tracking continuity under occlusion without introducing skew.
#
#   FIX-2   Centroid stored as int tuple; EMA computed on int distances.
#           Integer truncation on each frame accumulates rounding error in the
#           EMA filter over time, causing jitter at low-displacement values
#           near the STATIC/LOW MOTION boundary. Centroid components are now
#           kept as float throughout all internal calculations and only
#           converted to int at the final return boundary.
#
#   FIX-3   Landmark coordinate extraction assumed tuple unpacking p[0]/p[1].
#           If a landmark value is a list, np.ndarray, or dict (from some
#           HandStream variants) this raises TypeError. A dedicated
#           _extract_xy() helper safely extracts (x, y) from any of those
#           formats with a clear error path.
#
#   FIX-4   hand_index type safety — the method signature accepts int but
#           run_pipeline.py may pass a string key from hand.get("hand_index").
#           All dict keys are normalised to int via _safe_hand_index() before
#           reading or writing the temporal memory dicts.
#
#   FIX-5   No stale-entry eviction / unbounded memory growth.
#           The original _previous_centroids and _ema_displacement dicts grew
#           indefinitely as new hand indices appeared. reset_hand() was public
#           but never called automatically. Added reset_stale_hands() which
#           evicts any hand index not seen in the current frame — call it from
#           run_pipeline.py's motion analysis loop after processing all hands.
#
#   FIX-6   First-frame initialisation returned centroid immediately.
#           The original returned ("STATIC", centroid) on the first frame for
#           a hand, which is correct. This is preserved and explicitly
#           documented — the centroid is still useful even with no displacement
#           yet computed.
#
#   FIX-7   Threshold comparison used strict < for ACTIVE_CEILING.
#           "LOW MOTION <= 15px" per spec means displacement == 15 is LOW
#           MOTION, not ACTIVE MOTION. The original used `< self.ACTIVE_CEILING`
#           which is correct for the strict boundary but the threshold labelling
#           and inline comments were inconsistent. Clarified and made explicit.
#
#   FIX-8   STATIC_CEILING / ACTIVE_CEILING not configurable via config dict.
#           The original hard-coded both thresholds as class-level constants
#           with no config hook. Both are now read from config with clear
#           fallback defaults matching the spec (3px, 15px).
#
#   FIX-9   logger.info used multi-line f-string with \n.
#           Some log aggregators split or mangle embedded newlines in log
#           records. Startup log is now emitted as three separate INFO lines.
#
#   FIX-10  reset_hand() silently accepted None hand_index.
#           A None guard was present but the function returned without logging.
#           Now logs at DEBUG level for traceability.
# ============================================================================
from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional, Tuple, Union

logger = logging.getLogger("HOI.MotionAnalyzer")

# ---------------------------------------------------------------------------
# Palm anchor landmark IDs (stable metacarpal base joints + wrist root)
# ---------------------------------------------------------------------------
_PALM_ANCHOR_IDS: Tuple[int, ...] = (0, 5, 9, 13, 17)
_MIN_ANCHORS_REQUIRED: int = 2   # minimum valid anchors to compute centroid


class MotionAnalyzer:
    """
    Temporal motion analytics engine for the HOI Recognition Pipeline.

    Tracks palm centroid displacement frame-to-frame per hand, applies
    Exponential Moving Average (EMA) smoothing to suppress landmark jitter,
    and classifies each hand's motion into one of three states:

        STATIC       — displacement < static_threshold  (default  3 px)
        LOW MOTION   — displacement ≤ active_threshold  (default 15 px)
        ACTIVE MOTION — displacement > active_threshold

    Public API
    ──────────
    analyze_hand_dynamics(hand_index, landmarks) → (state: str, centroid: tuple | None)
    calculate_palm_centroid(landmarks)           → (cx, cy) | None
    reset_hand(hand_index)                       → None
    reset_stale_hands(active_indices)            → None
    """

    # ------------------------------------------------------------------ #
    #  Construction                                                        #
    # ------------------------------------------------------------------ #

    def __init__(
        self,
        config:    Optional[Dict[str, Any]] = None,
        ema_alpha: float                    = 0.3,
    ) -> None:
        """
        Parameters
        ──────────
        config    : Optional pipeline config dict.  Keys read (all optional):
                      config["stream"]["ema_alpha"]     float  EMA smoothing coefficient
                      config["motion"]["static_threshold"] float  STATIC ceiling (px)
                      config["motion"]["active_threshold"] float  ACTIVE floor (px)
                      config["ema_alpha"]               float  top-level fallback
        ema_alpha : Fallback smoothing coefficient when config is absent.
                    Must be in (0.0, 1.0].
        """
        cfg = config or {}

        # ── EMA alpha ─────────────────────────────────────────────────────
        resolved_alpha = ema_alpha
        try:
            stream_cfg = cfg.get("stream", {}) if isinstance(cfg, dict) else {}
            if isinstance(stream_cfg, dict) and "ema_alpha" in stream_cfg:
                resolved_alpha = float(stream_cfg["ema_alpha"])
            elif "ema_alpha" in cfg:
                resolved_alpha = float(cfg["ema_alpha"])
        except (ValueError, TypeError) as exc:
            logger.warning(
                f"[MotionAnalyzer] Could not parse ema_alpha from config: {exc}. "
                f"Using default {ema_alpha}."
            )

        if not (0.0 < resolved_alpha <= 1.0):
            logger.warning(
                f"[MotionAnalyzer] ema_alpha={resolved_alpha} out of range (0,1]. "
                "Clamping to 0.3."
            )
            resolved_alpha = 0.3

        self.ema_alpha: float = resolved_alpha

        # ── FIX-8: configurable motion thresholds ─────────────────────────
        motion_cfg = cfg.get("motion", {}) if isinstance(cfg, dict) else {}
        self.static_threshold: float = float(
            motion_cfg.get("static_threshold", 3.0)  if isinstance(motion_cfg, dict) else 3.0
        )
        self.active_threshold: float = float(
            motion_cfg.get("active_threshold", 15.0) if isinstance(motion_cfg, dict) else 15.0
        )

        if self.static_threshold >= self.active_threshold:
            logger.warning(
                f"[MotionAnalyzer] static_threshold ({self.static_threshold}) >= "
                f"active_threshold ({self.active_threshold}). Resetting to defaults 3 / 15."
            )
            self.static_threshold = 3.0
            self.active_threshold = 15.0

        # ── FIX-2: float-precision temporal memory ────────────────────────
        # Keys are always int (normalised in _safe_hand_index)
        self._previous_centroids: Dict[int, Optional[Tuple[float, float]]] = {}
        self._ema_displacement:   Dict[int, float]                         = {}

        # ── FIX-9: individual log lines for aggregator compatibility ──────
        logger.info("[MotionAnalyzer] Initialized.")
        logger.info(f"[MotionAnalyzer] EMA alpha       : {self.ema_alpha:.3f}")
        logger.info(
            f"[MotionAnalyzer] Thresholds     : "
            f"STATIC < {self.static_threshold}px | "
            f"LOW MOTION ≤ {self.active_threshold}px | "
            f"ACTIVE MOTION > {self.active_threshold}px"
        )

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def analyze_hand_dynamics(
        self,
        hand_index:             Union[int, str],
        denormalized_landmarks: Any,
    ) -> Tuple[str, Optional[Tuple[int, int]]]:
        """
        Compute EMA-smoothed palm displacement and classify motion state.

        Parameters
        ──────────
        hand_index             : Unique hand identifier (int or str — normalised internally).
        denormalized_landmarks : Landmark dict {int: (x_px, y_px)} in pixel space.
                                 None or empty dict → returns ("STATIC", None).

        Returns
        ───────
        (motion_state: str, centroid: (int, int) | None)

        motion_state is one of:
            "STATIC"        — ema displacement < static_threshold
            "LOW MOTION"    — ema displacement ≤ active_threshold
            "ACTIVE MOTION" — ema displacement > active_threshold
        centroid is the palm centroid in pixel space, or None on failure.
        """
        # ── FIX-4: normalise hand_index to int ────────────────────────────
        h_idx = _safe_hand_index(hand_index)
        if h_idx is None:
            logger.debug(f"[MotionAnalyzer] Invalid hand_index '{hand_index}' — returning STATIC.")
            return "STATIC", None

        # ── Input guard ───────────────────────────────────────────────────
        if not denormalized_landmarks or not isinstance(denormalized_landmarks, dict):
            return "STATIC", None

        try:
            # ── Step 1: palm centroid (float precision) ───────────────────
            centroid_f = self._compute_centroid_float(denormalized_landmarks)
            if centroid_f is None:
                return "STATIC", None

            # ── Step 2: previous centroid ────────────────────────────────
            prev_centroid = self._previous_centroids.get(h_idx)
            self._previous_centroids[h_idx] = centroid_f

            # ── FIX-6: first-frame initialisation ────────────────────────
            if prev_centroid is None:
                self._ema_displacement[h_idx] = 0.0
                centroid_px = _to_int_centroid(centroid_f)
                logger.debug(
                    f"[MotionAnalyzer] Hand {h_idx} first frame — "
                    f"centroid={centroid_px} | state=STATIC"
                )
                return "STATIC", centroid_px

            # ── Step 3: raw Euclidean displacement (float) ────────────────
            raw_disp = math.hypot(
                centroid_f[0] - prev_centroid[0],
                centroid_f[1] - prev_centroid[1],
            )

            # ── Step 4: EMA smoothing ─────────────────────────────────────
            prev_ema = self._ema_displacement.get(h_idx, 0.0)
            ema_disp = self.ema_alpha * raw_disp + (1.0 - self.ema_alpha) * prev_ema
            self._ema_displacement[h_idx] = ema_disp

            # ── Step 5: FIX-7: classify against thresholds ───────────────
            # Spec: STATIC < 3px | LOW MOTION ≤ 15px | ACTIVE > 15px
            if ema_disp < self.static_threshold:
                state = "STATIC"
            elif ema_disp <= self.active_threshold:
                state = "LOW MOTION"
            else:
                state = "ACTIVE MOTION"

            centroid_px = _to_int_centroid(centroid_f)

            logger.debug(
                f"[MotionAnalyzer] Hand {h_idx} | "
                f"centroid={centroid_px} | "
                f"raw={raw_disp:.2f}px | "
                f"ema={ema_disp:.2f}px | "
                f"state={state}"
            )

            return state, centroid_px

        except Exception as exc:
            logger.error(
                f"[MotionAnalyzer] analyze_hand_dynamics failed for hand {hand_index}: {exc}",
                exc_info=False,
            )
            return "STATIC", None

    def calculate_palm_centroid(
        self,
        landmarks: Any,
    ) -> Optional[Tuple[int, int]]:
        """
        Public accessor — compute palm centroid as integer pixel tuple.

        FIX-1: uses whatever subset of anchor IDs (0,5,9,13,17) is available,
        requiring at minimum _MIN_ANCHORS_REQUIRED (2) valid points.
        Returns None only when fewer than 2 anchors can be extracted.
        """
        result = self._compute_centroid_float(landmarks)
        if result is None:
            return None
        return _to_int_centroid(result)

    def reset_hand(self, hand_index: Union[int, str]) -> None:
        """
        Evict all temporal state for a single hand.

        Use when a hand track is lost (occlusion, video cut, scene change)
        to prevent stale centroid values producing artificial displacement
        spikes when the hand re-appears.
        """
        h_idx = _safe_hand_index(hand_index)
        if h_idx is None:
            logger.debug(f"[MotionAnalyzer] reset_hand: invalid hand_index '{hand_index}' — ignored.")
            return
        self._previous_centroids.pop(h_idx, None)
        self._ema_displacement.pop(h_idx, None)
        logger.debug(f"[MotionAnalyzer] Temporal state reset for hand {h_idx}.")

    def reset_stale_hands(self, active_indices: Any) -> None:
        """
        FIX-5: evict temporal state for any hand index NOT in active_indices.

        Call this at the end of each frame's motion analysis loop (in
        run_pipeline.py) with the set of hand indices seen this frame:

            motion_analyzer.reset_stale_hands(motion_data.keys())

        Prevents unbounded memory growth across long video sessions with
        many different hand tracks entering and leaving the scene.

        Parameters
        ──────────
        active_indices : Iterable of hand index values seen in the current frame.
        """
        try:
            active_set = {
                _safe_hand_index(i)
                for i in active_indices
                if _safe_hand_index(i) is not None
            }
        except Exception:
            return

        stale = [k for k in list(self._previous_centroids.keys()) if k not in active_set]
        for h_idx in stale:
            self._previous_centroids.pop(h_idx, None)
            self._ema_displacement.pop(h_idx, None)
            logger.debug(f"[MotionAnalyzer] Evicted stale hand index {h_idx} from temporal memory.")

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _compute_centroid_float(
        self,
        landmarks: Any,
    ) -> Optional[Tuple[float, float]]:
        """
        FIX-1 & FIX-2: compute palm centroid in float precision using whatever
        subset of anchor IDs is available (minimum _MIN_ANCHORS_REQUIRED).

        FIX-3: uses _extract_xy() to safely handle tuple, list, ndarray, dict
        landmark formats without raising TypeError.
        """
        if not landmarks or not isinstance(landmarks, dict):
            return None

        xs: list[float] = []
        ys: list[float] = []

        for lm_id in _PALM_ANCHOR_IDS:
            raw = landmarks.get(lm_id)
            if raw is None:
                continue
            point = _extract_xy(raw)
            if point is None:
                logger.debug(
                    f"[MotionAnalyzer] Landmark {lm_id} has unreadable coordinates: {raw!r}"
                )
                continue
            xs.append(point[0])
            ys.append(point[1])

        if len(xs) < _MIN_ANCHORS_REQUIRED:
            logger.debug(
                f"[MotionAnalyzer] Only {len(xs)} anchor(s) available "
                f"(need {_MIN_ANCHORS_REQUIRED}) — cannot compute centroid."
            )
            return None

        return (sum(xs) / len(xs), sum(ys) / len(ys))


# ============================================================================
# Module-level pure utility functions (no class state)
# ============================================================================

def _safe_hand_index(value: Any) -> Optional[int]:
    """
    FIX-4: normalise hand_index to int regardless of whether it arrives as
    int, str, np.integer, or anything else.  Returns None on failure.
    """
    if value is None:
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _extract_xy(raw: Any) -> Optional[Tuple[float, float]]:
    """
    FIX-3: safely extract (x, y) from a landmark value that may be:
    • tuple / list / ndarray  with at least 2 elements: raw[0], raw[1]
    • dict with "x" / "y" keys (legacy HandStream format)
    Returns None if extraction fails.
    """
    try:
        if isinstance(raw, dict):
            return (float(raw["x"]), float(raw["y"]))
        # tuple, list, np.ndarray, or anything subscriptable
        return (float(raw[0]), float(raw[1]))
    except Exception:
        return None


def _to_int_centroid(
    centroid: Tuple[float, float],
) -> Tuple[int, int]:
    """
    FIX-2: convert float centroid to int pixel tuple only at the output
    boundary, preserving float precision throughout all EMA calculations.
    """
    return (int(round(centroid[0])), int(round(centroid[1])))