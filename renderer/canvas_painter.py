# ============================================================================
# renderer/canvas_painter.py
# HOI Recognition Pipeline — Real-Time Visual Overlay Engine
#
# Author  : Senior Computer Vision Visualization Engineer
# Version : 2.0 — Production Stable
#
# Audit & Fixes applied in this version
# ──────────────────────────────────────
#   FIX-1   hand_results input format contract mismatch — CRITICAL.
#           The original _draw_hands_layer() called:
#               hand_results.get("hand_count", 0)
#               hand_results.get("hands", [])
#           treating hand_results as a dict-wrapper. The canonical HandStream
#           v2.0 output is a plain LIST:
#               [{"hand_index": int, "landmarks": {id:(x,y)}, ...}, ...]
#           draw() and _draw_hands_layer() are rewritten to handle BOTH list
#           and dict-wrapper formats via _parse_hand_list().
#
#   FIX-2   Landmark coordinates were denormalised INSIDE the renderer.
#           The original did: px = int(lm["x"] * width), treating landmarks
#           as normalised floats. HandStream v2.0 already delivers pixel
#           coordinates as (x_px, y_px) tuples. The renderer MUST NOT
#           re-scale already-pixel coordinates — doing so would multiply them
#           by frame width/height (e.g. 614 * 1280 = 785,920) producing
#           completely off-screen landmark positions.
#           The new code reads landmarks as pixel tuples directly with no
#           scaling, and includes a _is_normalised() heuristic guard to
#           detect and handle the legacy normalised format as a fallback.
#
#   FIX-3   Landmark dict format mismatch.
#           The original accessed landmarks as a list of dicts:
#               lm["id"], lm["x"], lm["y"]
#           The canonical format is a dict keyed by int:
#               {0: (x, y), 1: (x, y), ...}
#           All landmark reads use _get_landmark_px() which handles BOTH
#           formats defensively.
#
#   FIX-4   Interaction field keys mismatched canonical FusionEngine output.
#           The original read "interaction_type" and "object" from interaction
#           dicts. FusionEngine v2.0 uses "interaction" and "object_class".
#           All interaction field reads use dual-key lookup:
#               .get("interaction", .get("interaction_type", "UNKNOWN"))
#               .get("object_class", .get("object", "item"))
#
#   FIX-5   Unicode emoji in cv2.putText() causes silent rendering failure.
#           cv2.putText() uses a bitmap font and does not support Unicode
#           codepoints. Rendering "🚨" and "➔" silently drops the text or
#           renders garbage pixels on many OpenCV builds. All text labels
#           now use ASCII-only strings.
#
#   FIX-6   Interaction label used stack position (idx * 22) relative to
#           canvas top-left, which overlapped the HUD panel in the top-right
#           corner and also overlapped each other on dense frames. Labels are
#           now rendered near the associated object bbox (above the box) with
#           a safe fallback to stacked top-left if bbox is unavailable.
#
#   FIX-7   draw() checked hand_results.get("hand_count", 0) > 0 — raises
#           AttributeError when hand_results is a list. Guard replaced with
#           len(_parse_hand_list(hand_results)) > 0.
#
#   FIX-8   _draw_telemetry_hud() HUD panel used hardcoded width offset
#           canvas.shape[1] - 190 without clamping. On small frames (<190px
#           wide) x1 goes negative causing cv2.rectangle to raise. All HUD
#           coordinates are now clamped to frame bounds.
#
#   FIX-9   Interaction color mapping only triggered on "TOUCH"/"HOLD"/"PICK"
#           substring matches — missed FusionEngine v2.0 labels "TOUCHING"/
#           "HOLDING". Color map now uses a dict lookup with fallback.
#
#   FIX-10  Per-layer exception isolation.
#           The original wrapped the entire draw() body in one try/except.
#           A crash in _draw_objects_layer() would skip all remaining layers.
#           Each layer now has its own try/except so one layer failure never
#           prevents the others from rendering.
# ============================================================================
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("HOI.CanvasPainter")

# ---------------------------------------------------------------------------
# MediaPipe 21-point hand skeleton connection topology
# ---------------------------------------------------------------------------
_HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1),  (1, 2),  (2, 3),   (3, 4),    # Thumb
    (0, 5),  (5, 6),  (6, 7),   (7, 8),    # Index
    (0, 9),  (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14),(14, 15), (15, 16),  # Ring
    (0, 17), (17, 18),(18, 19), (19, 20),  # Pinky
    (5, 9),  (9, 13), (13, 17),            # Palm transverse arch
)

# Palm anchor IDs (matches MotionAnalyzer + FusionEngine)
_PALM_IDS: Tuple[int, ...] = (0, 5, 9, 13, 17)

# Primary fingertip IDs
_FINGERTIP_IDS: Tuple[int, ...] = (4, 8, 12, 16, 20)

# FIX-9: interaction label -> BGR colour map
_INTERACTION_COLORS: Dict[str, Tuple[int, int, int]] = {
    "TOUCHING":       (0, 0, 255),    # Red
    "TOUCH":          (0, 0, 255),
    "HOLDING":        (0, 165, 255),  # Orange
    "HOLD":           (0, 165, 255),
    "PICK":           (0, 200, 100),  # Green-orange
    "NEAR":           (255, 180, 0),  # Blue-gold
    "NEAR_TOUCH":     (255, 100, 0),  # Blue-orange
    "RELEASE":        (200, 200, 0),  # Cyan-ish
    "NO_INTERACTION": (150, 150, 150),
}
_DEFAULT_INTERACTION_COLOR: Tuple[int, int, int] = (0, 140, 255)  # Orange fallback


class CanvasPainter:
    """
    Production-grade real-time visual overlay engine for the HOI Pipeline.

    Renders four annotation layers per frame:
        Layer 1 — YOLO object bounding boxes + labels
        Layer 2 — MediaPipe hand skeleton + landmark joints
        Layer 3 — FusionEngine interaction labels + link lines
        Layer 4 — Telemetry HUD (object / hand / interaction counts)

    All layers are independently fault-isolated. A crash in one layer
    never prevents the others from rendering.

    draw() input formats
    ────────────────────
    hand_results : list[dict] (canonical HandStream v2.0)
                   OR dict-wrapper {"hands": [...], "hand_count": n}
    interactions : list[dict] with canonical keys
                   "hand_index", "object_class", "interaction", "object_bbox"
                   OR legacy alias keys — both supported.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or {}

        # Typography
        self.font            = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale_lbl  = float(cfg.get("font_scale_label", 0.45))
        self.font_scale_hud  = float(cfg.get("font_scale_hud",   0.40))
        self.text_thickness  = int(cfg.get("text_thickness", 1))

        # Colours (BGR)
        self.color_obj_idle:     Tuple[int,int,int] = (0, 220, 0)     # Green
        self.color_obj_active:   Tuple[int,int,int] = (0, 0, 230)     # Red
        self.color_hand_bone:    Tuple[int,int,int] = (255, 165, 0)   # Blue-orange
        self.color_hand_joint:   Tuple[int,int,int] = (255, 255, 0)   # Cyan
        self.color_fingertip:    Tuple[int,int,int] = (0, 0, 255)     # Bright red
        self.color_palm_poly:    Tuple[int,int,int] = (0, 215, 255)   # Gold
        self.color_hud_border:   Tuple[int,int,int] = (0, 255, 255)   # Yellow
        self.color_hud_text:     Tuple[int,int,int] = (255, 255, 255) # White
        self.color_shadow:       Tuple[int,int,int] = (0, 0, 0)       # Black
        self.color_white:        Tuple[int,int,int] = (255, 255, 255)

        # Geometry
        self.joint_radius:     int = int(cfg.get("joint_radius",     4))
        self.fingertip_radius: int = int(cfg.get("fingertip_radius", 7))
        self.center_radius:    int = int(cfg.get("center_radius",    3))

        logger.info("[CanvasPainter] Initialized.")

    # ================================================================
    # Public API
    # ================================================================

    def draw(
        self,
        frame:        np.ndarray,
        objects:      List[Dict[str, Any]],
        hand_results: Any,
        interactions: List[Dict[str, Any]],
    ) -> np.ndarray:
        """
        Compose all annotation layers onto a safe copy of the input frame.

        Parameters
        ──────────
        frame        : BGR numpy frame from VideoLoader.
        objects      : YOLO detection dicts from ObjectStream.
        hand_results : Hand landmark dicts from HandStream (list or dict-wrapper).
        interactions : HOI event dicts from FusionEngine.

        Returns
        ───────
        Annotated BGR frame (copy — original is never mutated).
        Returns original frame (or None-safe empty) on critical failure.
        """
        # FIX-1 / FIX-7: validate frame before anything
        if frame is None:
            return frame  # type: ignore[return-value]
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            return frame

        # Work on a copy — never mutate the original
        canvas = frame.copy()
        h, w   = canvas.shape[:2]

        # FIX-1: normalise hand_results to a flat list once
        parsed_hands = _parse_hand_list(hand_results)

        # Determine which objects are currently "active" (involved in interaction)
        active_bboxes = _collect_active_bboxes(interactions)

        # ── FIX-10: independently fault-isolated layers ────────────────────

        # Layer 1 — Object boxes
        try:
            if objects:
                self._draw_objects_layer(canvas, objects, active_bboxes)
        except Exception as exc:
            logger.error(f"[CanvasPainter] Layer 1 (objects) failed: {exc}", exc_info=False)

        # Layer 2 — Hand skeleton
        try:
            if parsed_hands:
                self._draw_hands_layer(canvas, parsed_hands, w, h)
        except Exception as exc:
            logger.error(f"[CanvasPainter] Layer 2 (hands) failed: {exc}", exc_info=False)

        # Layer 3 — Interaction overlays
        try:
            if interactions:
                self._draw_interactions_layer(canvas, interactions, h, w)
        except Exception as exc:
            logger.error(f"[CanvasPainter] Layer 3 (interactions) failed: {exc}", exc_info=False)

        # Layer 4 — Telemetry HUD
        try:
            self._draw_telemetry_hud(canvas, len(objects or []), len(parsed_hands), len(interactions or []))
        except Exception as exc:
            logger.error(f"[CanvasPainter] Layer 4 (HUD) failed: {exc}", exc_info=False)

        return canvas

    # ================================================================
    # Layer 1 — Object bounding boxes
    # ================================================================

    def _draw_objects_layer(
        self,
        canvas:        np.ndarray,
        objects:       List[Dict[str, Any]],
        active_bboxes: List[List[int]],
    ) -> None:
        """
        Draw YOLO bounding boxes with class labels and confidence scores.
        Boxes involved in an active interaction are drawn in red; others green.
        """
        for obj in objects:
            try:
                bbox = obj.get("bbox")
                if not bbox or len(bbox) < 4:
                    continue

                x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                if x1 >= x2 or y1 >= y2:
                    continue

                class_name = str(obj.get("class_name", "item"))
                confidence  = float(obj.get("confidence", 0.0))

                # Red if this bbox is in an active interaction, green otherwise
                colour = (
                    self.color_obj_active
                    if [x1, y1, x2, y2] in active_bboxes
                    else self.color_obj_idle
                )

                # Bounding rectangle
                cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 2, cv2.LINE_AA)

                # Object centroid marker
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.circle(canvas, (cx, cy), self.center_radius, colour, cv2.FILLED, cv2.LINE_AA)

                # Label with shadow
                label = f"{class_name} {confidence:.2f}"
                ty    = max(y1 - 6, 15)
                cv2.putText(canvas, label, (x1 + 1, ty + 1),
                            self.font, self.font_scale_lbl,
                            self.color_shadow, self.text_thickness + 1, cv2.LINE_AA)
                cv2.putText(canvas, label, (x1, ty),
                            self.font, self.font_scale_lbl,
                            colour, self.text_thickness, cv2.LINE_AA)

            except Exception as exc:
                logger.debug(f"[CanvasPainter] Object draw failed: {exc}")

    # ================================================================
    # Layer 2 — Hand skeleton
    # ================================================================

    def _draw_hands_layer(
        self,
        canvas:       np.ndarray,
        parsed_hands: List[Dict[str, Any]],
        frame_width:  int,
        frame_height: int,
    ) -> None:
        """
        Draw hand skeleton (bones + joints + palm polygon + fingertips).

        FIX-2: landmarks are expected in pixel space from HandStream v2.0.
        FIX-3: landmark dict is {int: (x_px, y_px)}, not a list of dicts.
        """
        for hand in parsed_hands:
            try:
                landmarks = hand.get("landmarks")
                if not landmarks:
                    continue

                # FIX-2 & FIX-3: build pixel_points from canonical dict format
                pixel_points: Dict[int, Tuple[int, int]] = {}
                for lm_id in range(21):
                    pt = _get_landmark_px(landmarks, lm_id, frame_width, frame_height)
                    if pt is not None:
                        pixel_points[lm_id] = pt

                if not pixel_points:
                    continue

                # 1. Bone connections
                for start_id, end_id in _HAND_CONNECTIONS:
                    p1 = pixel_points.get(start_id)
                    p2 = pixel_points.get(end_id)
                    if p1 and p2:
                        cv2.line(canvas, p1, p2, self.color_hand_bone, 2, cv2.LINE_AA)

                # 2. Palm polygon
                palm_verts = [pixel_points[pid] for pid in _PALM_IDS if pid in pixel_points]
                if len(palm_verts) >= 3:
                    pts = np.array(palm_verts, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(canvas, [pts], True, self.color_palm_poly, 1, cv2.LINE_AA)

                # 3. Joints (non-fingertip)
                fingertip_set = set(_FINGERTIP_IDS)
                for lm_id, pt in pixel_points.items():
                    if lm_id not in fingertip_set:
                        cv2.circle(canvas, pt, self.joint_radius,
                                   self.color_hand_joint, cv2.FILLED, cv2.LINE_AA)
                        cv2.circle(canvas, pt, self.joint_radius,
                                   self.color_shadow, 1, cv2.LINE_AA)

                # 4. Fingertips — larger, more prominent
                for tip_id in _FINGERTIP_IDS:
                    pt = pixel_points.get(tip_id)
                    if pt:
                        cv2.circle(canvas, pt, self.fingertip_radius,
                                   self.color_fingertip, cv2.FILLED, cv2.LINE_AA)
                        cv2.circle(canvas, pt, self.fingertip_radius + 1,
                                   self.color_white, 1, cv2.LINE_AA)

            except Exception as exc:
                logger.debug(f"[CanvasPainter] Hand draw failed: {exc}")

    # ================================================================
    # Layer 3 — Interaction overlays
    # ================================================================

    def _draw_interactions_layer(
        self,
        canvas:       np.ndarray,
        interactions: List[Dict[str, Any]],
        frame_height: int,
        frame_width:  int,
    ) -> None:
        """
        Draw interaction link lines and labels.

        FIX-4: reads canonical keys "interaction"/"object_class" with legacy
                alias fallback.
        FIX-5: ASCII-only text — no Unicode emoji in cv2.putText().
        FIX-6: label rendered near object bbox; stacked fallback if no bbox.
        FIX-9: colour resolved from dict lookup, not substring matching.
        """
        stack_y = 30  # fallback stacking position for labels without a bbox

        for event in interactions:
            try:
                if not isinstance(event, dict):
                    continue

                # FIX-4: dual-key field extraction
                interaction  = str(event.get("interaction",
                               event.get("interaction_type", "UNKNOWN")))
                object_class = str(event.get("object_class",
                               event.get("object", "item")))
                hand_index   = event.get("hand_index", event.get("hand_id", 0))

                # FIX-9: colour from dict lookup
                colour = _INTERACTION_COLORS.get(interaction, _DEFAULT_INTERACTION_COLOR)

                # FIX-6: prefer "object_bbox" (canonical) then "bbox" (alias)
                bbox = event.get("object_bbox", event.get("bbox"))

                # Fingertip anchor point
                fingertip = event.get("fingertip")

                # Draw link line between fingertip and object centroid
                if (fingertip and bbox
                        and isinstance(bbox, (list, tuple)) and len(bbox) >= 4):
                    try:
                        tx, ty  = int(fingertip[0]), int(fingertip[1])
                        bx1, by1, bx2, by2 = (int(bbox[0]), int(bbox[1]),
                                               int(bbox[2]), int(bbox[3]))
                        cx, cy  = (bx1 + bx2) // 2, (by1 + by2) // 2

                        cv2.line(canvas, (tx, ty), (cx, cy), colour, 2, cv2.LINE_AA)
                        cv2.circle(canvas, (tx, ty), 4, self.color_white, cv2.FILLED, cv2.LINE_AA)
                    except Exception:
                        pass

                # FIX-5 & FIX-6: ASCII label placed above the bbox
                # FIX-5: no emoji
                label = f"[H{hand_index}] {interaction}: {object_class.upper()}"

                if bbox and isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                    lx = int(bbox[0])
                    ly = max(int(bbox[1]) - 22, 20)
                else:
                    # Fallback: stack in top-left
                    lx = 12
                    ly = stack_y
                    stack_y += 22

                # Shadow pass then colour pass
                cv2.putText(canvas, label, (lx + 1, ly + 1),
                            self.font, 0.50,
                            self.color_shadow, 2, cv2.LINE_AA)
                cv2.putText(canvas, label, (lx, ly),
                            self.font, 0.50,
                            colour, 1, cv2.LINE_AA)

            except Exception as exc:
                logger.debug(f"[CanvasPainter] Interaction draw failed: {exc}")

    # ================================================================
    # Layer 4 — Telemetry HUD
    # ================================================================

    def _draw_telemetry_hud(
        self,
        canvas:      np.ndarray,
        total_objs:  int,
        total_hands: int,
        total_ints:  int,
    ) -> None:
        """
        Render a semi-transparent telemetry panel in the top-right corner.
        FIX-8: all coordinates clamped to frame bounds.
        """
        h, w = canvas.shape[:2]

        panel_w, panel_h = 185, 80
        margin           = 10

        # FIX-8: clamp to frame bounds
        x2 = max(panel_w + margin, w - margin)
        y1 = margin
        x1 = max(0, x2 - panel_w)
        y2 = min(h - margin, y1 + panel_h)

        # Semi-transparent dark background
        try:
            overlay = canvas.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), self.color_shadow, cv2.FILLED)
            cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0, dst=canvas)
        except Exception:
            pass

        # HUD border
        cv2.rectangle(canvas, (x1, y1), (x2, y2), self.color_hud_border, 1, cv2.LINE_AA)

        # HUD rows (ASCII-only, FIX-5)
        hud_lines = [
            f"OBJECTS : {total_objs}",
            f"HANDS   : {total_hands}",
            f"EVENTS  : {total_ints}",
        ]
        for i, line in enumerate(hud_lines):
            ty = y1 + 18 + i * 20
            if ty < y2:
                cv2.putText(canvas, line, (x1 + 8, ty),
                            self.font, self.font_scale_hud,
                            self.color_hud_text, self.text_thickness, cv2.LINE_AA)


# ============================================================================
# Module-level pure helpers
# ============================================================================

def _parse_hand_list(hand_results: Any) -> List[Dict[str, Any]]:
    """
    FIX-1: normalise hand_results to a flat list regardless of format.

    Canonical (HandStream v2.0) : list of dicts
    Legacy dict-wrapper         : {"hands": [...], "hand_count": n}
    Empty / None                : []
    """
    if not hand_results:
        return []
    if isinstance(hand_results, list):
        return hand_results
    if isinstance(hand_results, dict):
        return hand_results.get("hands", []) or []
    return []


def _get_landmark_px(
    landmarks:    Any,
    lm_id:        int,
    frame_width:  int,
    frame_height: int,
) -> Optional[Tuple[int, int]]:
    """
    FIX-2 & FIX-3: safely extract a pixel-space (x, y) landmark point.

    Canonical format  : {int: (x_px, y_px)}  — values already in pixel space
    Legacy format     : list of {"id":n, "x":f, "y":f} normalised floats
    Auto-detection    : if both x and y <= 1.0, treat as normalised and scale.
    """
    try:
        if isinstance(landmarks, dict):
            raw = landmarks.get(lm_id)
            if raw is None:
                return None
            if isinstance(raw, (tuple, list)) and len(raw) >= 2:
                x, y = float(raw[0]), float(raw[1])
            elif isinstance(raw, dict):
                x, y = float(raw["x"]), float(raw["y"])
            else:
                return None

        elif isinstance(landmarks, (list, tuple)):
            # Legacy: list indexed by lm_id, each element is {"id":n,"x":f,"y":f}
            if lm_id >= len(landmarks):
                return None
            item = landmarks[lm_id]
            if isinstance(item, dict):
                x, y = float(item.get("x", 0)), float(item.get("y", 0))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                x, y = float(item[0]), float(item[1])
            else:
                return None
        else:
            return None

        # FIX-2: auto-detect normalised coords and scale if needed
        if x <= 1.0 and y <= 1.0:
            x = x * frame_width
            y = y * frame_height

        return (int(round(x)), int(round(y)))

    except Exception:
        return None


def _collect_active_bboxes(
    interactions: List[Dict[str, Any]],
) -> List[List[int]]:
    """
    Return a list of bboxes that are involved in at least one interaction event.
    Used to colour active object boxes red in Layer 1.
    """
    active: List[List[int]] = []
    if not interactions:
        return active
    for event in interactions:
        if not isinstance(event, dict):
            continue
        bbox = event.get("object_bbox", event.get("bbox"))
        if bbox and isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            active.append([int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])])
    return active