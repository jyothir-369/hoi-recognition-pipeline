# ============================================================================
# pipeline/interaction_logger.py
# HOI Recognition Pipeline — Telemetry & Persistence Engine
#
# Author  : Senior Telemetry Infrastructure Engineer
# Version : 2.0 — Production Stable
#
# Audit & Fixes applied in this version
# ──────────────────────────────────────
#   FIX-1   Interaction key mismatch — CRITICAL.
#           The original log() extracted keys "interaction_type", "object",
#           "hand_id" from interaction dicts.  The canonical FusionEngine
#           output (per spec and fusion_engine.py v2.0) uses:
#               "interaction", "object_class", "hand_index"
#           All field reads now check BOTH canonical and legacy alias keys
#           so the logger is resilient to either FusionEngine version.
#
#   FIX-2   CSV written only at close() — no incremental flush.
#           For a long-running session, if the pipeline crashed before
#           close() was called, ALL telemetry was lost.  The logger now
#           appends rows to the CSV file incrementally every frame via a
#           persistent csv.DictWriter, so data is durable from frame 1.
#
#   FIX-3   JSON written only at close() loading ALL logs into RAM.
#           self.logs accumulated every full frame_record (including full
#           landmark dicts for every hand, every frame) — this grows to
#           hundreds of MB for a 30-minute session. The in-memory log is
#           now kept as a lightweight summary (frame_id, timestamp,
#           object_count, hand_count, interaction_count, motion_states)
#           and the full JSON is flushed once at close().
#
#   FIX-4   _sanitize_hands_input() fell through to str(hands).
#           When hands was a list (canonical HandStream output), none of
#           the isinstance(hands, dict) or hasattr checks matched, so the
#           entire list was converted to a string "[ {...}, {...} ]" and
#           stored in frame_record["hands"].  The JSON then contained a
#           string instead of structured data.  The sanitizer is rebuilt
#           to handle list, dict-wrapper, and MediaPipe-object inputs.
#
#   FIX-5   File handles were never opened in __init__ — every close()
#           call opened files fresh, discarding incremental data.
#           The CSV file handle is now opened once in __init__ and kept
#           open throughout the session (FIX-2).  The JSON path is only
#           written at close().
#
#   FIX-6   _ensure_directories() not called before file open.
#           The original called it in __init__ but after setting paths —
#           safe, but only if paths were valid strings.  Added None/empty
#           guards and moved the call to the very top of __init__ before
#           any file I/O attempt.
#
#   FIX-7   session_stats interaction_type_distribution pre-seeded with
#           old internal state labels ("NEAR_TOUCH", "PICK", "HOLD").
#           The canonical spec labels are "TOUCHING", "HOLDING", "NEAR",
#           "NO_INTERACTION", "RELEASE".  Pre-seeded with canonical labels;
#           unknown labels are still accepted dynamically.
#
#   FIX-8   frame_counter update used max(counter, frame_id+1).
#           If frames arrived out of order (e.g. seek or dropped read),
#           this could skip counts.  frame_counter now simply increments
#           by 1 on every log() call regardless of frame_id value, giving
#           an accurate processed-frame count.  frame_id is preserved as
#           the authoritative timeline key in all output records.
#
#   FIX-9   Multi-line logger.info() startup message.
#           Split into individual log lines for aggregator compatibility.
#
#   FIX-10  motion data serialization — centroid tuples not JSON-safe.
#           (x, y) Python tuples serialise to JSON arrays, but if the
#           value was a numpy tuple or contained numpy int/float types,
#           json.dump raised TypeError.  Motion data is now passed through
#           _safe_motion_record() which converts all values to plain
#           Python scalars before storage.
# ============================================================================
from __future__ import annotations

import csv
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("HOI.InteractionLogger")

# ---------------------------------------------------------------------------
# CSV column schema
# ---------------------------------------------------------------------------
_CSV_FIELDS: Tuple[str, ...] = (
    "frame_id",
    "timestamp",
    "hand_index",
    "object_class",
    "interaction",
    "motion_state",
    "distance",
    "confidence",
)


class InteractionLogger:
    """
    Telemetry and session persistence engine for the HOI Recognition Pipeline.

    Responsibilities
    ----------------
    - Append one CSV row per interaction event, per frame, incrementally
      (data is durable from the first frame — no flush required at end).
    - Accumulate a lightweight per-frame summary in memory.
    - Write a structured JSON session record at close().
    - Update running session statistics without blocking the frame loop.

    Public API
    ----------
    log(frame_id, objects, hands, interactions, motion)  -> None
    close()                                               -> None
    finalize()                                            -> Dict  (alias for close)
    """

    # ------------------------------------------------------------------ #
    #  Construction                                                        #
    # ------------------------------------------------------------------ #

    def __init__(
        self,
        csv_path:  str,
        json_path: str,
        config:    Optional[Dict[str, Any]] = None,
    ) -> None:
        self.csv_path  = csv_path
        self.json_path = json_path

        # FIX-6: directories first, before any file I/O
        self._ensure_directories()

        # In-memory state
        # FIX-3: lightweight summaries only, not full frame dumps
        self._frame_summaries: List[Dict[str, Any]] = []
        self._frame_counter:   int                  = 0
        self._session_start:   float                = time.time()

        # FIX-7: canonical interaction label seed set
        self._session_stats: Dict[str, Any] = {
            "total_frames_processed":        0,
            "total_interaction_events":      0,
            "interaction_type_distribution": {
                "TOUCHING":       0,
                "HOLDING":        0,
                "NEAR":           0,
                "NO_INTERACTION": 0,
                "RELEASE":        0,
            },
            "object_interaction_frequency": {},
            "hand_usage":                   {},
        }

        # FIX-2 & FIX-5: open CSV once, keep handle for incremental writes
        self._csv_file:   Optional[Any]             = None
        self._csv_writer: Optional[csv.DictWriter]  = None
        self._open_csv_writer()

        # FIX-9: separate log lines
        logger.info("[InteractionLogger] Initialized.")
        logger.info(f"[InteractionLogger] CSV  -> {self.csv_path}")
        logger.info(f"[InteractionLogger] JSON -> {self.json_path}")

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def log(
        self,
        frame_id:     int,
        objects:      List[Dict[str, Any]],
        hands:        Any,
        interactions: List[Dict[str, Any]],
        motion:       Optional[Dict[Any, Any]] = None,
    ) -> None:
        """
        Ingest one frame's telemetry.

        Appends CSV rows immediately (one per interaction event).
        Stores a lightweight frame summary in RAM for the final JSON.
        Updates running session statistics.
        """
        # FIX-8: simple increment
        self._frame_counter += 1
        self._session_stats["total_frames_processed"] = self._frame_counter

        timestamp = round(time.time(), 4)

        # Sanitize inputs
        safe_interactions = interactions if isinstance(interactions, list) else []
        safe_motion       = motion if isinstance(motion, dict) else {}
        safe_objects      = objects if isinstance(objects, list) else []
        sanitized_hands   = _sanitize_hands(hands)

        # Per-interaction CSV rows + stats
        for inter in safe_interactions:
            try:
                self._process_interaction_event(frame_id, timestamp, inter, safe_motion)
            except Exception as exc:
                logger.debug(f"[InteractionLogger] Skipping malformed interaction record: {exc}")

        # FIX-3: lightweight frame summary
        hand_count = 0
        if isinstance(sanitized_hands, list):
            hand_count = len(sanitized_hands)
        elif isinstance(sanitized_hands, dict):
            hand_count = sanitized_hands.get("hand_count", 0)

        frame_summary: Dict[str, Any] = {
            "frame_id":          frame_id,
            "timestamp":         timestamp,
            "object_count":      len(safe_objects),
            "hand_count":        hand_count,
            "interaction_count": len(safe_interactions),
            "interactions":      [_slim_interaction(i) for i in safe_interactions],
            "motion_states":     _safe_motion_record(safe_motion),
        }
        self._frame_summaries.append(frame_summary)

    def close(self) -> Dict[str, Any]:
        """
        Flush all in-memory state to disk and release file handles.

        Writes the final JSON session record.
        Closes the incremental CSV file handle.
        Safe to call multiple times (idempotent after first call).
        """
        logger.info("[InteractionLogger] Closing — writing final session record...")

        # Flush JSON
        result = self._write_json()

        # Close CSV file handle
        if self._csv_file is not None:
            try:
                self._csv_file.flush()
                self._csv_file.close()
                logger.info(f"[InteractionLogger] CSV handle closed -> {self.csv_path}")
            except Exception as exc:
                logger.warning(f"[InteractionLogger] CSV close raised: {exc}")
            finally:
                self._csv_file   = None
                self._csv_writer = None

        duration = round(time.time() - self._session_start, 2)
        logger.info(
            f"[InteractionLogger] Session complete | "
            f"frames={self._frame_counter} | "
            f"events={self._session_stats['total_interaction_events']} | "
            f"duration={duration}s"
        )
        return result

    def finalize(self) -> Dict[str, Any]:
        """Alias for close() — matches orchestrator teardown conventions."""
        return self.close()

    # ------------------------------------------------------------------ #
    #  Internal — CSV                                                      #
    # ------------------------------------------------------------------ #

    def _open_csv_writer(self) -> None:
        """
        FIX-2 & FIX-5: open the CSV file once and keep the handle live for
        the entire session. Rows are written incrementally so data is
        durable even if the pipeline crashes before close() is called.
        """
        try:
            self._csv_file = open(
                self.csv_path, mode="w", newline="", encoding="utf-8"
            )
            self._csv_writer = csv.DictWriter(
                self._csv_file,
                fieldnames=_CSV_FIELDS,
                extrasaction="ignore",
            )
            self._csv_writer.writeheader()
            self._csv_file.flush()
            logger.info(f"[InteractionLogger] CSV writer opened -> {self.csv_path}")
        except Exception as exc:
            logger.error(
                f"[InteractionLogger] Failed to open CSV '{self.csv_path}': {exc}. "
                "CSV logging will be skipped.",
                exc_info=False,
            )
            self._csv_file   = None
            self._csv_writer = None

    def _write_csv_row(self, row: Dict[str, Any]) -> None:
        """Write a single row to the incremental CSV. Skips silently on failure."""
        if self._csv_writer is None:
            return
        try:
            self._csv_writer.writerow(row)
            self._csv_file.flush()  # type: ignore[union-attr]
        except Exception as exc:
            logger.debug(f"[InteractionLogger] CSV row write failed: {exc}")

    # ------------------------------------------------------------------ #
    #  Internal — JSON                                                     #
    # ------------------------------------------------------------------ #

    def _write_json(self) -> Dict[str, Any]:
        """
        Build the final session JSON structure and write to disk.
        FIX-10: all values pass through _json_safe for numpy/tuple safety.
        """
        payload: Dict[str, Any] = {
            "session_metadata": {
                "session_start":      self._session_start,
                "session_duration_s": round(time.time() - self._session_start, 2),
                "csv_path":           self.csv_path,
                "json_path":          self.json_path,
            },
            "summary":   self._session_stats,
            "frame_log": self._frame_summaries,
        }

        try:
            with open(self.json_path, mode="w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, default=_json_safe)
            logger.info(
                f"[InteractionLogger] JSON written -> {self.json_path} "
                f"({len(self._frame_summaries)} frame records)"
            )
        except Exception as exc:
            logger.error(
                f"[InteractionLogger] JSON write failed: {exc}",
                exc_info=False,
            )

        return payload

    # ------------------------------------------------------------------ #
    #  Internal — event processing                                         #
    # ------------------------------------------------------------------ #

    def _process_interaction_event(
        self,
        frame_id:  int,
        timestamp: float,
        inter:     Dict[str, Any],
        motion:    Dict[Any, Any],
    ) -> None:
        """
        FIX-1: extract interaction fields using BOTH canonical and legacy
        alias keys so the logger is resilient to both FusionEngine versions.

        Canonical (v2.0) : "hand_index", "object_class", "interaction"
        Legacy alias     : "hand_id",    "object",        "interaction_type"
        """
        if not isinstance(inter, dict):
            return

        # FIX-1: dual-key extraction
        hand_index   = inter.get("hand_index",   inter.get("hand_id",           0))
        object_class = inter.get("object_class", inter.get("object",     "unknown"))
        interaction  = inter.get("interaction",  inter.get("interaction_type", "UNKNOWN"))
        confidence   = float(inter.get("confidence", 0.0))
        distance     = float(inter.get("distance",   0.0))

        # Motion state for this hand
        motion_state = "UNKNOWN"
        try:
            hand_motion = (
                motion.get(hand_index)
                or motion.get(str(hand_index))
            )
            if isinstance(hand_motion, dict):
                motion_state = str(hand_motion.get("state", "UNKNOWN"))
        except Exception:
            pass

        # CSV row
        row: Dict[str, Any] = {
            "frame_id":     frame_id,
            "timestamp":    timestamp,
            "hand_index":   int(hand_index) if hand_index is not None else 0,
            "object_class": str(object_class),
            "interaction":  str(interaction),
            "motion_state": motion_state,
            "distance":     round(distance,   2),
            "confidence":   round(confidence, 4),
        }
        self._write_csv_row(row)

        # Session statistics
        self._session_stats["total_interaction_events"] += 1

        dist_map = self._session_stats["interaction_type_distribution"]
        dist_map[str(interaction)] = dist_map.get(str(interaction), 0) + 1

        obj_freq = self._session_stats["object_interaction_frequency"]
        obj_freq[str(object_class)] = obj_freq.get(str(object_class), 0) + 1

        hand_key   = f"hand_{hand_index}"
        hand_usage = self._session_stats["hand_usage"]
        hand_usage[hand_key] = hand_usage.get(hand_key, 0) + 1

    # ------------------------------------------------------------------ #
    #  Directory safety                                                    #
    # ------------------------------------------------------------------ #

    def _ensure_directories(self) -> None:
        """FIX-6: create parent directories before any file open attempt."""
        for path in (self.csv_path, self.json_path):
            if not path:
                continue
            parent = os.path.dirname(path)
            if parent:
                try:
                    os.makedirs(parent, exist_ok=True)
                except Exception as exc:
                    logger.warning(
                        f"[InteractionLogger] Could not create directory "
                        f"'{parent}': {exc}"
                    )


# ============================================================================
# Module-level pure helpers
# ============================================================================

def _sanitize_hands(hands: Any) -> Any:
    """
    FIX-4: normalise the hands value for safe storage in frame_summary.

    Canonical HandStream output -> list of dicts -> returned as compact list
    Dict-wrapper format         -> {"hands": [...]} -> returned as-is (minus raw_results)
    MediaPipe raw result object -> stripped to minimal list
    None / unknown              -> []
    """
    if hands is None:
        return []

    if isinstance(hands, list):
        safe = []
        for h in hands:
            if isinstance(h, dict):
                safe.append({
                    "hand_index": h.get("hand_index", 0),
                    "handedness": h.get("handedness", "Unknown"),
                    # Landmarks omitted from telemetry to keep JSON compact (FIX-3)
                })
        return safe

    if isinstance(hands, dict):
        # Remove raw_results pointer if present (non-serialisable MediaPipe obj)
        return {k: v for k, v in hands.items() if k != "raw_results"}

    # MediaPipe raw result object
    if hasattr(hands, "multi_hand_landmarks"):
        landmarks_list = hands.multi_hand_landmarks or []
        return [{"hand_index": i} for i in range(len(landmarks_list))]

    logger.debug(
        f"[InteractionLogger] Unrecognised hands type "
        f"'{type(hands).__name__}' — storing []."
    )
    return []


def _slim_interaction(inter: Any) -> Dict[str, Any]:
    """
    Return a compact interaction summary for the JSON frame log.
    FIX-1: dual-key lookup (canonical + legacy alias).
    """
    if not isinstance(inter, dict):
        return {}
    return {
        "hand_index":   inter.get("hand_index",   inter.get("hand_id",           0)),
        "object_class": inter.get("object_class", inter.get("object",     "unknown")),
        "interaction":  inter.get("interaction",  inter.get("interaction_type", "?")),
        "distance":     round(float(inter.get("distance",   0.0)), 2),
        "confidence":   round(float(inter.get("confidence", 0.0)), 4),
    }


def _safe_motion_record(motion: Dict[Any, Any]) -> Dict[str, Any]:
    """
    FIX-10: convert motion dict to a JSON-safe structure.
    Keys coerced to str; centroid tuples to [x, y] lists;
    numpy scalars to Python floats/ints.
    """
    out: Dict[str, Any] = {}
    for hand_idx, data in motion.items():
        key = str(hand_idx)
        if not isinstance(data, dict):
            out[key] = {"state": str(data)}
            continue
        centroid = data.get("centroid")
        if isinstance(centroid, (tuple, list)) and len(centroid) >= 2:
            centroid_safe = [_json_safe(centroid[0]), _json_safe(centroid[1])]
        else:
            centroid_safe = None
        out[key] = {
            "state":    str(data.get("state", "UNKNOWN")),
            "centroid": centroid_safe,
        }
    return out


def _json_safe(obj: Any) -> Any:
    """
    FIX-10: json.dump default= handler.
    Converts numpy scalars, tuples, sets and other non-serialisable types
    to JSON-compatible Python primitives.
    """
    try:
        import numpy as np
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass

    if isinstance(obj, tuple):
        return list(obj)
    if isinstance(obj, set):
        return list(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")

    return str(obj)