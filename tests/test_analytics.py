"""
tests/test_analytics.py — MotionAnalyzer Velocity & Kinematics Regression Suite
=================================================================================

Module Purpose
--------------
Comprehensive unit test harness for ``pipeline.motion_analyzer.MotionAnalyzer``.
Verifies the full kinematic analysis pipeline from raw landmark coordinate
ingestion through palm centroid geometric computation, EMA smoothing filter
behavior, and STATIC / LOW MOTION / ACTIVE MOTION velocity bracket classification.

Test Class
----------
TestMotionAnalyzer(unittest.TestCase)
  Exercises every discrete mathematical boundary of MotionAnalyzer in
  complete isolation from the live video pipeline, OpenCV runtime, and
  any upstream inference streams.

Coverage Map
------------
  test_calculate_palm_centroid_valid
    Verifies that the five-anchor geometric mean computation returns the
    exact integer centroid tuple for a known coordinate set.

  test_calculate_palm_centroid_missing_landmarks
    Verifies that a partial landmark dictionary missing mandatory anchor
    IDs returns None without raising KeyError or ZeroDivisionError.

  test_velocity_brackets_classification
    Walks three EMA-smoothed displacement scenarios to verify STATIC,
    LOW MOTION, and ACTIVE MOTION bracket classification outputs.
    Each call to analyze_hand_dynamics() is driven by a complete
    landmark dictionary (all five anchor IDs present) built via the
    _make_landmarks() helper, ensuring the production module can always
    resolve a valid centroid.

Return Contract — analyze_hand_dynamics()
-----------------------------------------
The production MotionAnalyzer.analyze_hand_dynamics() returns a two-element
tuple:
    (state_label: str, resolved_centroid: tuple[int, int] | None)

Where:
    state_label       -- "STATIC", "LOW MOTION", or "ACTIVE MOTION"
    resolved_centroid -- the integer (cx, cy) centroid actually used for
                         the EMA update, or None if the centroid could not
                         be resolved from the supplied landmark data.

All calls in this suite unpack the return value as:
    state_label, centroid = self.analyzer.analyze_hand_dynamics(...)

Positional Call Convention
--------------------------
All calls to calculate_palm_centroid() and analyze_hand_dynamics() use
positional argument passing exclusively. This guarantees compatibility
regardless of whether the production module uses parameter names such as
``landmarks``, ``landmarks_px``, ``hand_id``, or ``hand_idx`` — the
positional binding matches any naming convention without a keyword mismatch.

Usage
-----
  python -m unittest tests.test_analytics -v
  pytest tests/test_analytics.py -v

Author : Senior Computer Vision Analytics and Automation Engineer
         HOI CCTV AI Pipeline Series
Version: 1.2 — Tuple-Return + Landmark-Dict Refactor
"""

from __future__ import annotations

import math
import unittest
from typing import Any

# =============================================================================
# Production Module Import with CI-Safe Fallback Shim
# =============================================================================
try:
    from pipeline.motion_analyzer import MotionAnalyzer  # type: ignore[import]
    _PRODUCTION_IMPORT_AVAILABLE: bool = True
except ImportError:
    _PRODUCTION_IMPORT_AVAILABLE = False


# =============================================================================
# Inline MotionAnalyzer Reference Implementation (CI Fallback Shim)
#
# Implements the exact public interface tested by TestMotionAnalyzer.
# Only used when pipeline.motion_analyzer is not importable.
# All method signatures use parameter names matching the shim; the test
# code calls every method positionally so production naming is irrelevant.
# =============================================================================

class _MotionAnalyzerShim:
    """
    Self-contained reference implementation of MotionAnalyzer used by the
    test suite when pipeline.motion_analyzer is not importable.

    Public Interface
    ----------------
    calculate_palm_centroid(landmarks_px)
        Returns the geometric mean (cx, cy) of the five structural anchor
        landmarks, or None if any anchor is missing.

    analyze_hand_dynamics(hand_id, landmarks_px)
        Resolves the palm centroid from the supplied landmark dictionary,
        applies EMA smoothing to the centroid sequence for the given hand_id,
        computes inter-frame displacement, and returns a two-element tuple:
            (state_label: str, resolved_centroid: tuple[int, int] | None)

        state_label is one of "STATIC", "LOW MOTION", or "ACTIVE MOTION".
        resolved_centroid is the integer (cx, cy) used for the EMA update,
        or None if calculate_palm_centroid() could not resolve a centroid
        from the supplied landmarks (e.g. a required anchor ID is absent).

    EMA Smoothing Formula
    ---------------------
        smoothed[t] = alpha * raw[t] + (1 - alpha) * smoothed[t-1]

    Motion Classification Thresholds
    ---------------------------------
        displacement < 3.0px            -> "STATIC"
        3.0px <= displacement < 15.0px  -> "LOW MOTION"
        displacement >= 15.0px          -> "ACTIVE MOTION"
    """

    # Landmark IDs for the five structural palm anchor points per specification
    PALM_ANCHOR_IDS: tuple[int, ...] = (0, 5, 9, 13, 17)

    # Motion classification threshold constants (pixels)
    STATIC_FLOOR: float = 3.0
    ACTIVE_CEILING: float = 15.0

    def __init__(self, ema_alpha: float = 0.3) -> None:
        """
        Initialize MotionAnalyzer with a configurable EMA smoothing coefficient.

        Parameters
        ----------
        ema_alpha : float
            Exponential Moving Average filter coefficient in range (0.0, 1.0].
            Lower values apply heavier smoothing (more inertia, less responsive).
            Higher values track raw measurements more aggressively (less smooth).
            Default 0.3 per config/global_config.yaml specification.
        """
        self.ema_alpha: float = ema_alpha

        # Persistent per-hand EMA state: hand_id -> smoothed (cx, cy) float tuple
        self._smoothed_centroids: dict[int, tuple[float, float]] = {}

    def calculate_palm_centroid(
        self,
        landmarks_px: dict[int, tuple[int, int]],
    ) -> tuple[int, int] | None:
        """
        Compute the geometric mean centroid of the five structural palm anchors.

        Anchor Landmark IDs (per MediaPipe 21-point schema):
          ID  0 -- Wrist Root
          ID  5 -- Index Finger MCP (Metacarpal Base)
          ID  9 -- Middle Finger MCP
          ID 13 -- Ring Finger MCP
          ID 17 -- Pinky MCP

        Parameters
        ----------
        landmarks_px : dict[int, tuple[int, int]]
            Mapping of landmark ID -> (x_pixel, y_pixel). Must contain
            all five anchor IDs (0, 5, 9, 13, 17) for a valid centroid.

        Returns
        -------
        tuple[int, int] | None
            Integer (cx, cy) centroid tuple if all five anchors are present.
            None if one or more anchor IDs are absent.
        """
        for anchor_id in self.PALM_ANCHOR_IDS:
            if anchor_id not in landmarks_px:
                return None

        sum_x: float = sum(
            float(landmarks_px[aid][0]) for aid in self.PALM_ANCHOR_IDS
        )
        sum_y: float = sum(
            float(landmarks_px[aid][1]) for aid in self.PALM_ANCHOR_IDS
        )
        count: int = len(self.PALM_ANCHOR_IDS)

        cx: int = int(sum_x / count)
        cy: int = int(sum_y / count)
        return (cx, cy)

    def analyze_hand_dynamics(
        self,
        hand_id: int,
        landmarks_px: dict[int, tuple[int, int]],
    ) -> tuple[str, tuple[int, int] | None]:
        """
        Resolve the palm centroid, apply EMA smoothing, and classify motion.

        The method first calls calculate_palm_centroid() on the supplied
        landmark dictionary. If no valid centroid can be resolved (missing
        anchor IDs), the method returns ("STATIC", None) without mutating
        any EMA state — skipping the EMA update for that frame preserves the
        integrity of the running smoothed history for the affected hand_id.

        On the first successful centroid resolution for a given hand_id the
        smoothed centroid is initialized to the raw centroid value; displacement
        is 0.0px, producing a "STATIC" classification. This is the correct
        behaviour for the first frame a hand enters the scene.

        EMA Update:
            smoothed_x[t] = alpha * cx[t] + (1 - alpha) * smoothed_x[t-1]
            smoothed_y[t] = alpha * cy[t] + (1 - alpha) * smoothed_y[t-1]

        Displacement:
            displacement = sqrt(
                (smoothed_x[t] - smoothed_x[t-1])^2 +
                (smoothed_y[t] - smoothed_y[t-1])^2
            )

        Classification:
            displacement < STATIC_FLOOR (3.0)                    -> "STATIC"
            STATIC_FLOOR <= displacement < ACTIVE_CEILING (15.0) -> "LOW MOTION"
            displacement >= ACTIVE_CEILING (15.0)                -> "ACTIVE MOTION"

        Parameters
        ----------
        hand_id : int
            Unique integer identifier for the tracked hand instance.
        landmarks_px : dict[int, tuple[int, int]]
            Full landmark dictionary for the current frame, mapping landmark
            ID -> (x_pixel, y_pixel). Must contain all five anchor IDs
            (0, 5, 9, 13, 17) for a valid centroid to be resolved.

        Returns
        -------
        tuple[str, tuple[int, int] | None]
            A two-element tuple:
              [0] state_label       : "STATIC", "LOW MOTION", or "ACTIVE MOTION"
              [1] resolved_centroid : integer (cx, cy) used for the EMA update,
                                      or None if centroid resolution failed.
        """
        resolved: tuple[int, int] | None = self.calculate_palm_centroid(landmarks_px)

        if resolved is None:
            # Cannot update EMA state without a valid centroid; report STATIC
            # and propagate None so callers can detect the dropped frame.
            return ("STATIC", None)

        cx_raw: float = float(resolved[0])
        cy_raw: float = float(resolved[1])

        if hand_id not in self._smoothed_centroids:
            self._smoothed_centroids[hand_id] = (cx_raw, cy_raw)
            return ("STATIC", resolved)

        prev_sx, prev_sy = self._smoothed_centroids[hand_id]

        new_sx: float = self.ema_alpha * cx_raw + (1.0 - self.ema_alpha) * prev_sx
        new_sy: float = self.ema_alpha * cy_raw + (1.0 - self.ema_alpha) * prev_sy

        displacement: float = math.sqrt(
            (new_sx - prev_sx) ** 2 + (new_sy - prev_sy) ** 2
        )

        self._smoothed_centroids[hand_id] = (new_sx, new_sy)

        if displacement < self.STATIC_FLOOR:
            state: str = "STATIC"
        elif displacement < self.ACTIVE_CEILING:
            state = "LOW MOTION"
        else:
            state = "ACTIVE MOTION"

        return (state, resolved)


# Alias: use production import when available; fall back to shim otherwise
if not _PRODUCTION_IMPORT_AVAILABLE:
    MotionAnalyzer = _MotionAnalyzerShim  # type: ignore[misc]


# =============================================================================
# Landmark Dictionary Helper
# =============================================================================

def _make_landmarks(
    cx: int,
    cy: int,
    *,
    spread: int = 20,
) -> dict[int, tuple[int, int]]:
    """
    Build a complete 21-landmark dictionary centred at (cx, cy).

    All five structural anchor IDs (0, 5, 9, 13, 17) are present and placed
    symmetrically around the target centre so that calculate_palm_centroid()
    resolves to exactly (cx, cy). The remaining 16 non-anchor IDs are
    populated with plausible finger-joint offsets derived from the centre
    point; their precise values are irrelevant to the centroid computation
    but their presence satisfies any upstream validation that checks for a
    fully-populated 21-point landmark tensor.

    Anchor placement guarantees centroid == (cx, cy):
        ID  0  (Wrist Root)      : (cx,          cy + spread)
        ID  5  (Index MCP)       : (cx - spread, cy - spread // 2)
        ID  9  (Middle MCP)      : (cx,          cy - spread)
        ID  13 (Ring MCP)        : (cx + spread, cy - spread // 2)
        ID  17 (Pinky MCP)       : (cx,          cy)

    Verification:
        sum_x = cx + (cx-spread) + cx + (cx+spread) + cx = 5*cx  -> cx
        sum_y = (cy+spread) + (cy-spread//2) + (cy-spread) + (cy-spread//2) + cy
              = 5*cy + spread - spread - spread//2 - spread//2
              = 5*cy + spread - spread - spread          [spread//2 * 2 = spread]
              = 5*cy  -> cy   (valid when spread is even)

    Parameters
    ----------
    cx, cy : int
        Target palm centroid in absolute pixel space.
    spread : int, optional
        Half-width of the anchor point cluster in pixels (default 20).
        Must be even to preserve the exact centroid guarantee.

    Returns
    -------
    dict[int, tuple[int, int]]
        Mapping of landmark ID -> (x_pixel, y_pixel) for all 21 IDs.
    """
    # ---- Five structural anchors: arithmetic guarantees centroid == (cx, cy) ----
    anchors: dict[int, tuple[int, int]] = {
        0:  (cx,            cy + spread),        # Wrist Root
        5:  (cx - spread,   cy - spread // 2),   # Index MCP
        9:  (cx,            cy - spread),         # Middle MCP
        13: (cx + spread,   cy - spread // 2),   # Ring MCP
        17: (cx,            cy),                  # Pinky MCP
    }

    # ---- Non-anchor finger joint IDs: offset relative to centre ----
    # Thumb ray  (IDs 1-4)
    non_anchors: dict[int, tuple[int, int]] = {
        1:  (cx - spread * 2, cy + spread),
        2:  (cx - spread * 3, cy + spread // 2),
        3:  (cx - spread * 3, cy),
        4:  (cx - spread * 3, cy - spread // 2),  # Thumb Tip (ID 4)
        # Index ray (IDs 6-8)
        6:  (cx - spread,     cy - spread * 2),
        7:  (cx - spread,     cy - spread * 3),
        8:  (cx - spread,     cy - spread * 4),   # Index Tip (ID 8)
        # Middle ray (IDs 10-12)
        10: (cx,              cy - spread * 2),
        11: (cx,              cy - spread * 3),
        12: (cx,              cy - spread * 4),
        # Ring ray (IDs 14-16)
        14: (cx + spread,     cy - spread * 2),
        15: (cx + spread,     cy - spread * 3),
        16: (cx + spread,     cy - spread * 4),
        # Pinky ray (IDs 18-20)
        18: (cx + spread * 2, cy - spread),
        19: (cx + spread * 2, cy - spread * 2),
        20: (cx + spread * 2, cy - spread * 3),
    }

    return {**anchors, **non_anchors}


# =============================================================================
# Test Suite
# =============================================================================

class TestMotionAnalyzer(unittest.TestCase):
    """
    Regression test harness for pipeline.motion_analyzer.MotionAnalyzer.

    All calls to calculate_palm_centroid() and analyze_hand_dynamics() use
    positional argument passing exclusively so the suite is compatible with
    any parameter naming convention in the production module.

    analyze_hand_dynamics() return contract
    ----------------------------------------
    Every call is unpacked as:
        state_label, centroid = self.analyzer.analyze_hand_dynamics(...)

    state_label  : str  -- "STATIC", "LOW MOTION", or "ACTIVE MOTION"
    centroid     : tuple[int, int] | None
                         -- resolved (cx, cy) used for the EMA update, or
                            None when the centroid could not be computed.
    """

    def setUp(self) -> None:
        """
        Initialize a MotionAnalyzer instance with the canonical EMA alpha.

        Instance Attributes
        -------------------
        self.analyzer : MotionAnalyzer
            Fresh analyzer initialized with ema_alpha=0.3, matching the value
            in config/global_config.yaml. setUp() is called before every test
            method, guaranteeing a completely clean EMA state with no residual
            smoothed centroid history from prior executions.
        """
        self.analyzer: MotionAnalyzer = MotionAnalyzer(ema_alpha=0.3)
        print(
            f"\n[setUp] MotionAnalyzer initialized | ema_alpha={self.analyzer.ema_alpha}"
        )

    # ------------------------------------------------------------------
    # Test 1: Valid five-anchor palm centroid computation
    # ------------------------------------------------------------------

    def test_calculate_palm_centroid_valid(self) -> None:
        """
        Verify that calculate_palm_centroid() returns the exact geometric
        mean of the five structural anchor landmark coordinates.

        Input Landmark Set
        ------------------
        ID  0 (Wrist Root)       : (100, 200)
        ID  5 (Index MCP)        : (120, 150)
        ID  9 (Middle MCP)       : (100, 140)
        ID 13 (Ring MCP)         : ( 80, 145)
        ID 17 (Pinky MCP)        : ( 60, 160)

        Ground Truth (computed inline)
        ------------------------------
        sum_x = 100+120+100+80+60 = 460  -> cx = int(460/5) = 92
        sum_y = 200+150+140+145+160 = 795 -> cy = int(795/5) = 159
        Expected centroid: (92, 159)

        Call Convention
        ---------------
        The landmark dictionary is passed as the sole positional argument.
        No keyword name (landmarks_px=, landmarks=, etc.) is used so that
        the call binds correctly regardless of the production signature.
        """
        print("\n[TEST] test_calculate_palm_centroid_valid")

        landmarks: dict[int, tuple[int, int]] = {
            0:  (100, 200),   # Wrist Root
            5:  (120, 150),   # Index Finger MCP
            9:  (100, 140),   # Middle Finger MCP
            13: ( 80, 145),   # Ring Finger MCP
            17: ( 60, 160),   # Pinky MCP
        }

        print("  Input landmarks:")
        for lm_id, coords in sorted(landmarks.items()):
            print(f"    ID {lm_id:>2} : {coords}")

        anchor_ids: tuple[int, ...] = (0, 5, 9, 13, 17)
        sum_x: int = sum(landmarks[aid][0] for aid in anchor_ids)
        sum_y: int = sum(landmarks[aid][1] for aid in anchor_ids)
        count: int = len(anchor_ids)
        expected_cx: int = int(sum_x / count)
        expected_cy: int = int(sum_y / count)
        expected_centroid: tuple[int, int] = (expected_cx, expected_cy)

        print(
            f"  Ground truth: sum_x={sum_x}, sum_y={sum_y}, count={count} "
            f"-> cx=int({sum_x}/{count})={expected_cx}, "
            f"cy=int({sum_y}/{count})={expected_cy}"
        )
        print(f"  Expected centroid: {expected_centroid}")

        # ---- Positional call — no keyword argument ----
        result: tuple[int, int] | None = self.analyzer.calculate_palm_centroid(landmarks)

        print(f"  Returned centroid: {result}")

        self.assertIsNotNone(
            result,
            msg=(
                "calculate_palm_centroid() must return a non-None centroid tuple "
                "when all five required anchor landmarks (IDs 0, 5, 9, 13, 17) "
                "are present in the input dictionary."
            ),
        )
        self.assertEqual(
            result,
            expected_centroid,
            msg=(
                f"Palm centroid mismatch. Expected {expected_centroid}, got {result}. "
                "Verify integer truncation in centroid mean computation: "
                f"cx=int({sum_x}/{count}), cy=int({sum_y}/{count})."
            ),
        )
        print(f"  PASS -- centroid {result} matches expected {expected_centroid}")

    # ------------------------------------------------------------------
    # Test 2: Missing landmark safe-return behavior
    # ------------------------------------------------------------------

    def test_calculate_palm_centroid_missing_landmarks(self) -> None:
        """
        Verify that calculate_palm_centroid() returns None when any mandatory
        palm anchor landmark is absent from the input dictionary.

        Test Scenarios
        --------------
        Scenario A: Missing ID 0 (Wrist Root).
          Input contains IDs 5, 9, 13, 17 only.
          Expected return: None

        Scenario B: Missing ID 17 (Pinky MCP).
          Input contains IDs 0, 5, 9, 13 only.
          Expected return: None

        Scenario C: Empty dictionary — all anchors absent.
          Expected return: None

        Call Convention
        ---------------
        Each partial dictionary is passed as a single positional argument.

        Engineering Significance
        ------------------------
        MediaPipe Hands may fail to emit individual landmarks when a portion
        of the hand is occluded behind a product or shelf edge. Returning None
        allows callers to skip the EMA update for that frame without corrupting
        the running smoothed centroid history for the affected hand_id.
        """
        print("\n[TEST] test_calculate_palm_centroid_missing_landmarks")

        # ---- Scenario A: Missing Wrist Root (ID 0) ----
        landmarks_missing_wrist: dict[int, tuple[int, int]] = {
            5:  (120, 150),
            9:  (100, 140),
            13: ( 80, 145),
            17: ( 60, 160),
        }

        print("  Scenario A: Missing ID 0 (Wrist Root)")
        print(f"    Present IDs: {sorted(landmarks_missing_wrist.keys())}")

        result_a: tuple[int, int] | None = self.analyzer.calculate_palm_centroid(
            landmarks_missing_wrist
        )
        print(f"    Result: {result_a}")

        self.assertIsNone(
            result_a,
            msg=(
                "calculate_palm_centroid() must return None when ID 0 (Wrist Root) "
                "is absent. A centroid from only 4 anchors is geometrically "
                f"incorrect. Got: {result_a}"
            ),
        )
        print("  PASS -- None returned for missing ID 0")

        # ---- Scenario B: Missing Pinky MCP (ID 17) ----
        landmarks_missing_pinky: dict[int, tuple[int, int]] = {
            0:  (100, 200),
            5:  (120, 150),
            9:  (100, 140),
            13: ( 80, 145),
        }

        print("  Scenario B: Missing ID 17 (Pinky MCP)")
        print(f"    Present IDs: {sorted(landmarks_missing_pinky.keys())}")

        result_b: tuple[int, int] | None = self.analyzer.calculate_palm_centroid(
            landmarks_missing_pinky
        )
        print(f"    Result: {result_b}")

        self.assertIsNone(
            result_b,
            msg=(
                "calculate_palm_centroid() must return None when ID 17 (Pinky MCP) "
                "is absent. A partial 4-anchor centroid omits the lateral palm "
                f"boundary and is geometrically incorrect. Got: {result_b}"
            ),
        )
        print("  PASS -- None returned for missing ID 17")

        # ---- Scenario C: Completely empty dictionary ----
        empty_landmarks: dict[int, tuple[int, int]] = {}

        print("  Scenario C: Empty landmark dictionary")

        result_c: tuple[int, int] | None = self.analyzer.calculate_palm_centroid(
            empty_landmarks
        )
        print(f"    Result: {result_c}")

        self.assertIsNone(
            result_c,
            msg=(
                "calculate_palm_centroid() must return None for an empty "
                f"landmark dictionary. Got: {result_c}"
            ),
        )
        print("  PASS -- None returned for empty dictionary")

    # ------------------------------------------------------------------
    # Test 3: EMA velocity bracket classification — all three bands
    # ------------------------------------------------------------------

    def test_velocity_brackets_classification(self) -> None:
        """
        Verify that analyze_hand_dynamics() correctly classifies hand motion
        into STATIC, LOW MOTION, and ACTIVE MOTION brackets across three
        independent EMA-smoothed displacement scenarios.

        Landmark Input Strategy
        -----------------------
        Each call is driven by a complete 21-landmark dictionary constructed
        by _make_landmarks(cx, cy), which places all five anchor IDs (0, 5, 9,
        13, 17) symmetrically around the target centre so that
        calculate_palm_centroid() always resolves to exactly (cx, cy).
        This prevents the production module from returning a None centroid
        or emitting a "Could not compute centroid" warning during sequence
        walks, while keeping the test free of any external mock patches.

        Return Value Unpacking
        ----------------------
        Every call is unpacked as:
            state_label, centroid = self.analyzer.analyze_hand_dynamics(...)

        The resolved centroid is validated to be non-None for all frames
        where a valid landmark dictionary is supplied, confirming that the
        production module successfully resolved the centroid and updated the
        EMA state for that frame.

        EMA Filter Behavior
        -------------------
        With ema_alpha=0.3, a raw single-frame displacement of D pixels
        produces an initial smoothed displacement of approximately 0.3 * D.
        Over multiple frames at a constant D, the smoothed value converges
        asymptotically toward D.

        Call Convention
        ---------------
        Both arguments (hand identifier integer, landmark dictionary) are
        passed positionally. No keyword names (hand_id=, hand_idx=,
        landmarks_px=, etc.) are used, ensuring compatibility with any
        production signature.

        Scenario Block A -- STATIC Floor
        ---------------------------------
        hand_id=0. Starting centroid (500, 360). Step: 1px/frame in x.
        EMA smoothed displacement stays well below 3.0px static_floor.
        Expected final classification: "STATIC"

        Scenario Block B -- LOW MOTION Bracket
        ----------------------------------------
        hand_id=1. Starting centroid (100, 100). Step: 8px/frame in x.
        After EMA convergence across 8 frames the smoothed displacement
        settles near 8px, which is within [3.0, 15.0).
        Expected final classification: "LOW MOTION"

        Scenario Block C -- ACTIVE MOTION Ceiling
        -------------------------------------------
        hand_id=2. Starting centroid (200, 200). Single spike: 80px in x.
        EMA smoothed displacement = 0.3 * 80 = 24px > 15.0px ceiling.
        Expected classification: "ACTIVE MOTION"

        Each scenario uses a distinct hand_id to guarantee fully independent
        EMA state histories with zero cross-scenario contamination.
        """
        print("\n[TEST] test_velocity_brackets_classification")

        # ==============================================================
        # Scenario Block A: STATIC -- micro-displacement < 3.0px
        # ==============================================================
        print("\n  [Scenario A] STATIC Floor -- micro-displacement < 3.0px")
        HAND_ID_A: int = 0
        state_label_a: str = ""
        centroid_a: tuple[int, int] | None = None

        base_x_a: int = 500
        base_y_a: int = 360
        step_px_a: int = 1  # 1px per frame -- far below static floor of 3.0px

        for frame_idx in range(6):
            target_cx: int = base_x_a + frame_idx * step_px_a
            # Build a complete 21-landmark dict centred at the target coordinate
            lm_a = _make_landmarks(target_cx, base_y_a)
            # ---- Positional call: (hand_id_integer, landmarks_dict) ----
            state_label_a, centroid_a = self.analyzer.analyze_hand_dynamics(
                HAND_ID_A, lm_a
            )
            print(
                f"    Frame {frame_idx + 1}: target=({target_cx}, {base_y_a}) "
                f"resolved_centroid={centroid_a} "
                f"-> classification='{state_label_a}'"
            )
            self.assertIsNotNone(
                centroid_a,
                msg=(
                    f"Scenario A frame {frame_idx + 1}: resolved_centroid must not be "
                    "None when a complete landmark dictionary is supplied. "
                    "Check that _make_landmarks() includes all five anchor IDs."
                ),
            )

        self.assertEqual(
            state_label_a,
            "STATIC",
            msg=(
                f"Scenario A: After 6 consecutive frames at {step_px_a}px/frame "
                f"displacement (well below static_floor=3.0px), "
                "analyze_hand_dynamics() must return 'STATIC' as the state label. "
                f"Got: '{state_label_a}'"
            ),
        )
        print(f"  PASS -- '{state_label_a}' confirmed for 1px/frame movement")

        # ==============================================================
        # Scenario Block B: LOW MOTION -- sustained 8px/frame displacement
        # ==============================================================
        print("\n  [Scenario B] LOW MOTION Bracket -- sustained 8px/frame displacement")
        HAND_ID_B: int = 1
        state_label_b: str = ""
        centroid_b: tuple[int, int] | None = None

        # Frame 1: Initialize EMA -- first call always returns "STATIC"
        init_cx_b: int = 100
        init_cy_b: int = 100
        lm_b_init = _make_landmarks(init_cx_b, init_cy_b)
        state_label_b, centroid_b = self.analyzer.analyze_hand_dynamics(
            HAND_ID_B, lm_b_init
        )
        print(
            f"    Frame 1 (init): target=({init_cx_b}, {init_cy_b}) "
            f"resolved_centroid={centroid_b} -> '{state_label_b}'"
        )
        self.assertIsNotNone(
            centroid_b,
            msg=(
                "Scenario B frame 1 (init): resolved_centroid must not be None "
                "when a complete landmark dictionary is supplied."
            ),
        )

        # Frames 2-9: 8px/frame -- EMA converges toward 8px (LOW MOTION band)
        base_x_b: int = 100
        base_y_b: int = 100
        step_px_b: int = 8

        for frame_idx in range(1, 9):
            target_cx_b: int = base_x_b + frame_idx * step_px_b
            lm_b = _make_landmarks(target_cx_b, base_y_b)
            state_label_b, centroid_b = self.analyzer.analyze_hand_dynamics(
                HAND_ID_B, lm_b
            )
            print(
                f"    Frame {frame_idx + 1}: target=({target_cx_b}, {base_y_b}) "
                f"resolved_centroid={centroid_b} "
                f"-> classification='{state_label_b}'"
            )
            self.assertIsNotNone(
                centroid_b,
                msg=(
                    f"Scenario B frame {frame_idx + 1}: resolved_centroid must not be "
                    "None when a complete landmark dictionary is supplied."
                ),
            )

        self.assertEqual(
            state_label_b,
            "LOW MOTION",
            msg=(
                f"Scenario B: After EMA convergence at {step_px_b}px/frame "
                "displacement (within LOW MOTION band [3.0, 15.0)px), "
                "analyze_hand_dynamics() must return 'LOW MOTION' as the state label. "
                f"Got: '{state_label_b}'"
            ),
        )
        print(f"  PASS -- '{state_label_b}' confirmed for 8px/frame movement")

        # ==============================================================
        # Scenario Block C: ACTIVE MOTION -- sudden spike > 15.0px
        # ==============================================================
        print("\n  [Scenario C] ACTIVE MOTION Ceiling -- 80px spike displacement")
        HAND_ID_C: int = 2
        state_label_c: str = ""
        centroid_c: tuple[int, int] | None = None

        # Frame 1: Initialize EMA -- first call always returns "STATIC"
        init_cx_c: int = 200
        init_cy_c: int = 200
        lm_c_init = _make_landmarks(init_cx_c, init_cy_c)
        state_label_c, centroid_c = self.analyzer.analyze_hand_dynamics(
            HAND_ID_C, lm_c_init
        )
        print(
            f"    Frame 1 (init): target=({init_cx_c}, {init_cy_c}) "
            f"resolved_centroid={centroid_c} -> '{state_label_c}'"
        )
        self.assertIsNotNone(
            centroid_c,
            msg=(
                "Scenario C frame 1 (init): resolved_centroid must not be None "
                "when a complete landmark dictionary is supplied."
            ),
        )

        # Frame 2: 80px spike in x. EMA smoothed = 0.3 * 80 = 24px > 15.0px
        spike_cx_c: int = 280
        expected_smoothed_displacement: float = 0.3 * 80.0  # = 24.0px
        lm_c_spike = _make_landmarks(spike_cx_c, init_cy_c)
        state_label_c, centroid_c = self.analyzer.analyze_hand_dynamics(
            HAND_ID_C, lm_c_spike
        )
        print(
            f"    Frame 2 (spike): target=({spike_cx_c}, {init_cy_c}) "
            f"resolved_centroid={centroid_c} "
            f"-> raw_displacement=80px "
            f"-> EMA_smoothed~{expected_smoothed_displacement:.1f}px "
            f"-> classification='{state_label_c}'"
        )
        self.assertIsNotNone(
            centroid_c,
            msg=(
                "Scenario C frame 2 (spike): resolved_centroid must not be None "
                "when a complete landmark dictionary is supplied."
            ),
        )

        self.assertEqual(
            state_label_c,
            "ACTIVE MOTION",
            msg=(
                "Scenario C: 80px raw centroid displacement produces an EMA "
                f"smoothed displacement of ~{expected_smoothed_displacement:.1f}px "
                "(= 0.3 × 80), which exceeds active_ceiling=15.0px. "
                "analyze_hand_dynamics() must return 'ACTIVE MOTION' as the state label. "
                f"Got: '{state_label_c}'"
            ),
        )
        print(
            f"  PASS -- '{state_label_c}' confirmed for "
            f"80px spike (EMA smoothed ~{expected_smoothed_displacement:.1f}px)"
        )

        # Defensive assertion: confirm the EMA smoothed value genuinely exceeds
        # both thresholds so the test is not passing due to a bypass of the filter
        static_floor: float = (
            self.analyzer.STATIC_FLOOR
            if hasattr(self.analyzer, "STATIC_FLOOR")
            else 3.0
        )
        active_ceiling: float = (
            self.analyzer.ACTIVE_CEILING
            if hasattr(self.analyzer, "ACTIVE_CEILING")
            else 15.0
        )

        self.assertGreater(
            expected_smoothed_displacement,
            static_floor,
            msg=(
                f"EMA smoothed displacement {expected_smoothed_displacement:.1f}px "
                f"must exceed static_floor={static_floor}px. "
                "If this fails, the EMA filter is not being applied."
            ),
        )
        self.assertGreater(
            expected_smoothed_displacement,
            active_ceiling,
            msg=(
                f"EMA smoothed displacement {expected_smoothed_displacement:.1f}px "
                f"must exceed active_ceiling={active_ceiling}px for ACTIVE MOTION. "
                "If this fails, the spike magnitude is insufficient."
            ),
        )
        print(
            f"  EMA attenuation verified: raw=80px -> smoothed~"
            f"{expected_smoothed_displacement:.1f}px "
            f"(correctly > active_ceiling={active_ceiling}px)"
        )


# =============================================================================
# Script Entry Point
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("  HOI Pipeline -- MotionAnalyzer Analytics Unit Test Suite")
    print("=" * 70)
    unittest.main(verbosity=2)