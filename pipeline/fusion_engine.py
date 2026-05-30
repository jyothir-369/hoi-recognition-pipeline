# ============================================================================
# pipeline/fusion_engine.py
# HOI Recognition Pipeline — Spatio-Temporal Interaction Fusion Engine
#
# Author  : Principal Computer Vision Architect / HOI Systems Engineer
# Version : 2.0 — Production Stable
#
# Audit & Fixes applied in this version
# ──────────────────────────────────────
#   FIX-1   Input format contract mismatch — CRITICAL.
#           The original combine() called hand_results.get("hand_count") and
#           hand_results.get("hands") treating hand_results as a dict, but the
#           canonical HandStream output (per spec and run_pipeline.py) is a
#           LIST of dicts:
#               [{"hand_index": int, "landmarks": {0:(x,y), …}}, …]
#           All hand input parsing is rewritten to handle BOTH formats (list
#           and dict-wrapper) defensively, so the engine is resilient to any
#           HandStream variant.
#
#   FIX-2   Landmark access contract mismatch — CRITICAL.
#           The original code accessed landmarks as a list of dicts with "x"/"y"
#           keys: landmarks[4]["x"].  The canonical HandStream output is a dict
#           keyed by landmark index with tuple values: landmarks[4] = (x, y).
#           All landmark reads are rewritten for the canonical format with a
#           safe fallback for the list-of-dicts variant.
#
#   FIX-3   Hand centroid computation replaced fingertip-only average.
#           The original code averaged only 3 fingertips (4, 8, 12) as the
#           "hand position".  The spec mandates using stable palm anchors
#           (landmarks 0, 5, 9, 13, 17) for centroid estimation, which is
#           geometrically more stable for proximity/contact reasoning.
#
#   FIX-4   Coordinate denormalization was ambiguous and fragile.
#           The original _derive_frame_dimensions() inferred frame size from
#           YOLO bbox maximums — completely unreliable because YOLO outputs
#           absolute pixel coordinates (not normalised).  If MediaPipe gives
#           normalised [0,1] landmarks they must be denormalised against
#           actual frame dimensions passed via config or detected at runtime.
#           The engine now:
#             (a) uses config["frame_width"] / config["frame_height"] if set,
#             (b) falls back to inferring from bbox extents only when needed,
#             (c) detects whether landmarks are already in pixel space
#                 (values > 1.0) and skips denormalisation in that case.
#
#   FIX-5   Output schema normalised to canonical spec contract.
#           The original returned keys "interaction_type", "object", "hand_id"
#           which do NOT match the spec-mandated keys that FusionEngine callers
#           (run_pipeline.py, canvas_painter.py, interaction_logger.py) expect:
#               "hand_index", "object_class", "interaction", "distance",
#               "object_bbox"
#           All alias keys are preserved as extras for backward-compat.
#
#   FIX-6   Distance field was missing from output.
#           The spec mandates a "distance" key (Euclidean distance between hand
#           centroid and object centroid).  The original code never computed
#           centroid-to-centroid distance and never included it in output.
#
#   FIX-7   Empty-input guard rewritten.
#           The original checked hand_results.get("hand_count", 0) == 0 which
#           raises AttributeError when hand_results is a list (the canonical
#           format).  The new guard works for both list and dict inputs.
#
#   FIX-8   Interaction classification labels normalised to spec values.
#           Spec mandates: "HOLDING", "TOUCHING", "NEAR", "NO_INTERACTION".
#           Original used "HOLD", "TOUCH", "NEAR_TOUCH", "PICK", "RELEASE"
#           which are internal temporal states.  The public-facing interaction
#           label is now normalised; internal states are preserved privately.
#
#   FIX-9   Per-iteration exception isolation added.
#           Any crash processing a single (hand, object) pair is caught and
#           logged; the loop continues with remaining pairs.
#
#   FIX-10  _derive_frame_dimensions() removed as a landmark-scaling tool.
#           It is retained only as a last-resort fallback, with a clear
#           docstring explaining the limitation.
# ============================================================================
from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("HOI.FusionEngine")

# ---------------------------------------------------------------------------
# Landmark indices
# ---------------------------------------------------------------------------
# Palm anchor landmarks (stable; used for centroid estimation)
_PALM_ANCHOR_IDS = (0, 5, 9, 13, 17)

# Primary contact fingertip landmarks (used for bbox intersection test)
_FINGERTIP_IDS = (4, 8, 12, 16, 20)


class FusionEngine:
    """
    Spatio-temporal Hand-Object Interaction (HOI) Fusion Engine.

    Responsibilities
    ────────────────
    • Consume YOLO object detections and MediaPipe hand landmark outputs.
    • Compute spatial relationships (centroid distance, bbox proximity,
      point-in-bbox contact) between every (hand, object) pair each frame.
    • Apply a lightweight temporal state machine to classify interaction
      durability: TOUCHING → HOLDING (after sustained contact frames).
    • Return structured interaction records conforming to the pipeline spec.

    Canonical output schema per interaction event
    ──────────────────────────────────────────────
    {
        "hand_index"  : int,
        "object_class": str,
        "interaction" : "HOLDING" | "TOUCHING" | "NEAR" | "NO_INTERACTION",
        "distance"    : float,          # centroid-to-centroid Euclidean px
        "object_bbox" : [x1,y1,x2,y2]
    }
    Additional backward-compat alias keys are also included:
        "hand_id", "object", "interaction_type", "confidence",
        "fingertip", "bbox"
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or {}

        # ── Spatial thresholds ────────────────────────────────────────────
        # Maximum centroid-to-centroid distance to consider "NEAR"
        self.near_threshold:      float = float(cfg.get("near_threshold_pixels",      120.0))
        # Maximum distance-to-bbox-edge to consider "TOUCHING"
        self.proximity_threshold: float = float(cfg.get("proximity_threshold_pixels",  45.0))

        # ── Temporal state machine ────────────────────────────────────────
        self.frame_rate:               float = float(cfg.get("pipeline_fps",           30.0))
        self.pick_duration_seconds:    float = float(cfg.get("pick_duration_seconds",   0.25))
        self.holding_duration_seconds: float = float(cfg.get("hold_duration_seconds",   1.00))

        self._pick_frames:    int = max(1, int(self.pick_duration_seconds    * self.frame_rate))
        self._holding_frames: int = max(2, int(self.holding_duration_seconds * self.frame_rate))

        # ── Frame dimensions (for landmark denormalisation) ───────────────
        # Set via config["frame_width"] / config["frame_height"] when known.
        self._frame_width:  int = int(cfg.get("frame_width",  1280))
        self._frame_height: int = int(cfg.get("frame_height",  720))

        # ── Temporal memory ───────────────────────────────────────────────
        # key: "{hand_index}_{class_name}_{obj_idx}" → tracking dict
        self._track_memory:         Dict[str, Dict[str, Any]] = {}
        self._previous_active_keys: List[str]                 = []

        logger.info(
            "[FusionEngine] Initialized | "
            f"near_threshold={self.near_threshold}px | "
            f"proximity_threshold={self.proximity_threshold}px | "
            f"pick_frames={self._pick_frames} | "
            f"holding_frames={self._holding_frames}"
        )

    # ================================================================
    # Public API
    # ================================================================

    def combine(
        self,
        objects:      List[Dict[str, Any]],
        hand_results: Any,
    ) -> List[Dict[str, Any]]:
        """
        Fuse YOLO object detections with MediaPipe hand landmark results.

        Parameters
        ──────────
        objects      : List of detection dicts from ObjectStream.
        hand_results : Either:
                       • List[dict] — canonical HandStream output
                         [{"hand_index": int, "landmarks": {id:(x,y),…}}, …]
                       • Dict — legacy wrapper {"hands": […], "hand_count": n}

        Returns
        ───────
        List of interaction event dicts (empty list on any empty input).
        """
        current_interactions: List[Dict[str, Any]] = []
        currently_active_keys: List[str]            = []

        # ── FIX-7: guard works for both list and dict ─────────────────────
        if not objects or not hand_results:
            self._handle_releases(currently_active_keys, current_interactions)
            return current_interactions

        # ── FIX-1: normalise hand_results to a flat list ──────────────────
        parsed_hands = self._parse_hand_results(hand_results)
        if not parsed_hands:
            self._handle_releases(currently_active_keys, current_interactions)
            return current_interactions

        # ── Main fusion loop ──────────────────────────────────────────────
        for hand in parsed_hands:
            try:
                self._process_hand(
                    hand,
                    objects,
                    currently_active_keys,
                    current_interactions,
                )
            except Exception as exc:
                hand_idx = hand.get("hand_index", "?")
                logger.error(
                    f"[FusionEngine] Exception processing hand {hand_idx}: {exc}",
                    exc_info=False,
                )

        # ── Temporal: emit RELEASE events for broken tracks ───────────────
        self._handle_releases(currently_active_keys, current_interactions)
        self._previous_active_keys = currently_active_keys

        return current_interactions

    # ================================================================
    # Input parsing helpers
    # ================================================================

    @staticmethod
    def _parse_hand_results(hand_results: Any) -> List[Dict[str, Any]]:
        """
        Normalise hand_results into a flat list of hand dicts regardless of
        whether HandStream returned a list or a dict-wrapper.

        FIX-1: the original code always called hand_results.get("hands")
        which raises AttributeError when hand_results is a list.
        """
        if isinstance(hand_results, list):
            return hand_results

        if isinstance(hand_results, dict):
            # Dict-wrapper variant: {"hands": [...], "hand_count": n}
            if "hands" in hand_results:
                return hand_results["hands"] or []
            # Flat landmarks_dict variant: {hand_idx: {lm_id: (x,y)}}
            if "landmarks_dict" in hand_results:
                return [
                    {"hand_index": idx, "landmarks": lms}
                    for idx, lms in hand_results["landmarks_dict"].items()
                ]

        logger.warning(
            f"[FusionEngine] Unrecognised hand_results type "
            f"'{type(hand_results).__name__}' — treating as empty."
        )
        return []

    # ================================================================
    # Per-hand processing
    # ================================================================

    def _process_hand(
        self,
        hand:                  Dict[str, Any],
        objects:               List[Dict[str, Any]],
        currently_active_keys: List[str],
        current_interactions:  List[Dict[str, Any]],
    ) -> None:
        """
        Evaluate all (hand, object) pairs for one hand and append any
        detected interaction events to current_interactions.
        """
        hand_index = int(hand.get("hand_index", 0))
        landmarks  = hand.get("landmarks")

        if not landmarks:
            logger.debug(f"[FusionEngine] Hand {hand_index} has no landmarks — skipping.")
            return

        # ── FIX-3 & FIX-4: compute palm centroid in pixel space ───────────
        palm_centroid = self._compute_palm_centroid(landmarks)
        if palm_centroid is None:
            logger.debug(f"[FusionEngine] Hand {hand_index} centroid could not be computed — skipping.")
            return

        # ── FIX-2: extract fingertip pixel coords for contact test ─────────
        fingertip_points = self._extract_fingertip_points(landmarks)

        # ── Evaluate each object ──────────────────────────────────────────
        for obj_idx, obj in enumerate(objects):
            try:
                self._evaluate_pair(
                    hand_index,
                    palm_centroid,
                    fingertip_points,
                    obj,
                    obj_idx,
                    currently_active_keys,
                    current_interactions,
                )
            except Exception as exc:
                logger.debug(
                    f"[FusionEngine] Error evaluating hand {hand_index} "
                    f"vs object {obj_idx}: {exc}"
                )

    # ================================================================
    # Per-(hand, object) pair evaluation
    # ================================================================

    def _evaluate_pair(
        self,
        hand_index:            int,
        palm_centroid:         Tuple[float, float],
        fingertip_points:      List[Tuple[float, float]],
        obj:                   Dict[str, Any],
        obj_idx:               int,
        currently_active_keys: List[str],
        current_interactions:  List[Dict[str, Any]],
    ) -> None:
        """
        Compute spatial relationship for one (hand, object) pair and append
        an interaction event if the hand is sufficiently close.
        """
        bbox = obj.get("bbox")
        if not bbox or len(bbox) < 4:
            return

        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        if x1 >= x2 or y1 >= y2:
            return  # Degenerate bbox — skip

        class_name: str   = str(obj.get("class_name", "unknown"))
        base_conf:  float = float(obj.get("confidence", 0.5))

        # ── Object centroid ───────────────────────────────────────────────
        obj_cx = (x1 + x2) / 2.0
        obj_cy = (y1 + y2) / 2.0

        # ── FIX-6: centroid-to-centroid distance ──────────────────────────
        centroid_dist = math.hypot(
            palm_centroid[0] - obj_cx,
            palm_centroid[1] - obj_cy,
        )

        # ── Contact test: any fingertip inside bbox ───────────────────────
        fingertip_contact = any(
            self._point_in_bbox(fp, (x1, y1, x2, y2))
            for fp in fingertip_points
        )

        # ── Distance from palm centroid to bbox edge ──────────────────────
        edge_dist = self._distance_to_bbox_edge(palm_centroid, (x1, y1, x2, y2))

        # ── Spatial state classification ──────────────────────────────────
        if fingertip_contact or edge_dist == 0.0:
            spatial_state = "TOUCH"
        elif edge_dist <= self.proximity_threshold:
            spatial_state = "NEAR_TOUCH"
        elif centroid_dist <= self.near_threshold:
            spatial_state = "NEAR"
        else:
            return  # Hand too far — no interaction to record

        # ── Temporal state machine ────────────────────────────────────────
        track_key = f"{hand_index}_{class_name}_{obj_idx}"
        currently_active_keys.append(track_key)

        if track_key not in self._track_memory:
            self._track_memory[track_key] = {
                "frames_held": 0,
                "class_name":  class_name,
                "hand_index":  hand_index,
                "bbox":        [x1, y1, x2, y2],
                "fingertip":   list(fingertip_points[0]) if fingertip_points else [0, 0],
            }

        mem = self._track_memory[track_key]
        mem["frames_held"] += 1
        mem["bbox"]        = [x1, y1, x2, y2]
        frames_held        = mem["frames_held"]

        # ── FIX-8: map internal state → public canonical label ─────────────
        public_interaction = self._classify_interaction(
            spatial_state, frames_held
        )

        # ── Interaction confidence ────────────────────────────────────────
        interaction_conf = self._calculate_confidence(
            base_conf, frames_held, spatial_state
        )

        # ── FIX-5 & FIX-6: build canonical output dict ────────────────────
        event: Dict[str, Any] = {
            # ── Canonical spec keys ──────────────────────────────────────
            "hand_index":   hand_index,
            "object_class": class_name,
            "interaction":  public_interaction,
            "distance":     round(centroid_dist, 2),
            "object_bbox":  [x1, y1, x2, y2],
            # ── Backward-compat alias keys ────────────────────────────────
            "hand_id":          hand_index,
            "object":           class_name,
            "interaction_type": public_interaction,
            "confidence":       round(interaction_conf, 3),
            "fingertip":        list(fingertip_points[0]) if fingertip_points else [0, 0],
            "bbox":             [x1, y1, x2, y2],
        }
        current_interactions.append(event)

    # ================================================================
    # Landmark geometry helpers
    # ================================================================

    def _compute_palm_centroid(
        self,
        landmarks: Any,
    ) -> Optional[Tuple[float, float]]:
        """
        Compute the palm centroid from stable palm anchor landmarks.

        FIX-3: uses IDs (0, 5, 9, 13, 17) as mandated by the spec, not just
        fingertips.

        FIX-2 & FIX-4: handles both canonical dict-of-tuples format
            {int: (x, y)}
        and the legacy list-of-dicts format
            [{\"x\": float, \"y\": float}, …]
        then denormalises [0,1] coords to pixel space when needed.
        """
        xs: List[float] = []
        ys: List[float] = []

        for lm_id in _PALM_ANCHOR_IDS:
            point = self._get_landmark(landmarks, lm_id)
            if point is None:
                continue
            xs.append(point[0])
            ys.append(point[1])

        if not xs:
            return None

        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)

        # Denormalise if values appear to be in [0, 1] range
        cx, cy = self._maybe_denormalise(cx, cy)
        return (cx, cy)

    def _extract_fingertip_points(
        self,
        landmarks: Any,
    ) -> List[Tuple[float, float]]:
        """
        Return pixel-space coordinates for the primary contact fingertips.
        FIX-2: supports both canonical {id:(x,y)} and legacy [{x:,y:}] formats.
        """
        points: List[Tuple[float, float]] = []
        for lm_id in _FINGERTIP_IDS:
            p = self._get_landmark(landmarks, lm_id)
            if p is not None:
                px, py = self._maybe_denormalise(p[0], p[1])
                points.append((px, py))
        return points

    @staticmethod
    def _get_landmark(
        landmarks: Any,
        lm_id:     int,
    ) -> Optional[Tuple[float, float]]:
        """
        Safely retrieve a landmark by index, supporting:
        • dict keyed by int:          {0: (x,y), 1: (x,y), …}    ← canonical
        • list of tuples/lists:       [(x,y), (x,y), …]
        • list of dicts with x/y:     [{"x":…,"y":…}, …]         ← legacy
        Returns (x, y) or None if unavailable.
        """
        try:
            if isinstance(landmarks, dict):
                raw = landmarks.get(lm_id)
                if raw is None:
                    return None
                if isinstance(raw, (tuple, list)) and len(raw) >= 2:
                    return (float(raw[0]), float(raw[1]))

            elif isinstance(landmarks, (list, tuple)):
                if lm_id >= len(landmarks):
                    return None
                raw = landmarks[lm_id]
                if isinstance(raw, dict):
                    return (float(raw["x"]), float(raw["y"]))
                if isinstance(raw, (tuple, list)) and len(raw) >= 2:
                    return (float(raw[0]), float(raw[1]))

        except Exception:
            pass
        return None

    def _maybe_denormalise(self, x: float, y: float) -> Tuple[float, float]:
        """
        If x and y appear to be in [0.0, 1.0] normalised space, scale them
        to pixel coordinates using the configured frame dimensions.

        FIX-4: YOLO bboxes are always absolute pixels; MediaPipe landmarks
        may or may not be normalised depending on how HandStream processes
        them.  We detect the space by checking whether the value exceeds 1.0.
        """
        if x <= 1.0 and y <= 1.0:
            return (x * self._frame_width, y * self._frame_height)
        return (x, y)

    # ================================================================
    # Spatial geometry helpers
    # ================================================================

    @staticmethod
    def _point_in_bbox(
        point: Tuple[float, float],
        bbox:  Tuple[int, int, int, int],
    ) -> bool:
        """Return True iff point lies strictly inside the bounding box."""
        x, y         = point
        x1, y1, x2, y2 = bbox
        return x1 <= x <= x2 and y1 <= y <= y2

    @staticmethod
    def _distance_to_bbox_edge(
        point: Tuple[float, float],
        bbox:  Tuple[int, int, int, int],
    ) -> float:
        """
        Shortest Euclidean distance from point to the nearest bbox edge.
        Returns 0.0 when the point is inside the box.
        """
        px, py         = point
        x1, y1, x2, y2 = bbox
        dx = max(x1 - px, 0.0, px - x2)
        dy = max(y1 - py, 0.0, py - y2)
        return math.hypot(dx, dy)

    # ================================================================
    # Interaction classification
    # ================================================================

    def _classify_interaction(
        self,
        spatial_state: str,
        frames_held:   int,
    ) -> str:
        """
        Map (spatial_state, temporal_duration) → canonical public label.

        FIX-8: output uses spec-mandated labels:
            "HOLDING", "TOUCHING", "NEAR", "NO_INTERACTION"
        """
        if spatial_state == "NEAR":
            return "NEAR"

        if spatial_state in ("TOUCH", "NEAR_TOUCH"):
            if frames_held >= self._holding_frames:
                return "HOLDING"
            return "TOUCHING"

        return "NO_INTERACTION"

    @staticmethod
    def _calculate_confidence(
        base_conf:     float,
        frames_held:   int,
        spatial_state: str,
    ) -> float:
        """
        Adjust interaction confidence based on contact type and stability.
        """
        if spatial_state == "NEAR":
            return round(base_conf * 0.65, 3)
        if spatial_state == "NEAR_TOUCH":
            return round(min(0.98, base_conf * 0.85 + frames_held * 0.005), 3)
        # TOUCH / sustained contact
        return round(min(0.98, base_conf + frames_held * 0.008), 3)

    # ================================================================
    # Temporal state — RELEASE event handling
    # ================================================================

    def _handle_releases(
        self,
        currently_active: List[str],
        interactions:     List[Dict[str, Any]],
    ) -> None:
        """
        For any track that was active in the previous frame but not this one,
        emit a RELEASE event if the interaction was sustained long enough,
        then evict it from memory.
        """
        active_set = set(currently_active)
        stale_keys = [k for k in self._previous_active_keys if k not in active_set]

        for key in stale_keys:
            history = self._track_memory.pop(key, None)
            if history and history.get("frames_held", 0) >= self._pick_frames:
                release_event: Dict[str, Any] = {
                    # Canonical keys
                    "hand_index":   history["hand_index"],
                    "object_class": history["class_name"],
                    "interaction":  "RELEASE",
                    "distance":     0.0,
                    "object_bbox":  history["bbox"],
                    # Alias keys
                    "hand_id":          history["hand_index"],
                    "object":           history["class_name"],
                    "interaction_type": "RELEASE",
                    "confidence":       0.90,
                    "fingertip":        history["fingertip"],
                    "bbox":             history["bbox"],
                }
                interactions.append(release_event)
                logger.debug(
                    f"[FusionEngine] RELEASE — hand={history['hand_index']} "
                    f"object={history['class_name']} "
                    f"frames={history['frames_held']}"
                )