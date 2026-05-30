"""
ingestion/video_loader.py
HOI Recognition Pipeline — Video Ingestion Subsystem

Author  : Senior Video Infrastructure Engineer
Version : 2.0 — Production Stable

Audit & Fixes applied in this version
──────────────────────────────────────
  AUDIT-1  Full indentation audit — every class block, method, conditional,
           loop, try/except, and return statement verified for correctness.
           Previous IndentationError after get_attribute() body is resolved.

  AUDIT-2  read_frame() return contract enforced unconditionally:
           ALWAYS returns (bool, ndarray | None) — no exceptions, no alternate
           signatures, no possibility of an unpacking error in the caller.

  AUDIT-3  All code paths that could silently return a non-tuple are guarded
           with explicit top-of-method early-returns.

  AUDIT-4  open_stream() raises RuntimeError only after logging clearly;
           callers that rely on is_open() instead of catching the exception
           are safe because cap is left as None on failure.

  AUDIT-5  get_attribute() body indentation previously caused an orphan block;
           re-verified with uniform 4-space indentation throughout.

  AUDIT-6  release() double-call safety — calling release() on an already-
           released loader is idempotent (cap is set to None after first call).

  AUDIT-7  Webcam index passed as string ("0", "1") is normalised to int so
           cv2.VideoCapture receives the correct type.

  AUDIT-8  Boolean isinstance guard — isinstance(True, int) is True in Python;
           the source validator explicitly rejects bool values to prevent
           VideoCapture(True) being silently accepted as index 1.

  AUDIT-9  resize guard — only invoked when the decoded frame dimensions
           actually differ from target, avoiding a redundant copy every frame.

  AUDIT-10 Context manager __exit__ catches and logs exceptions before
           delegating to release() so resources are always freed.
"""

from __future__ import annotations

import os
import logging
from typing import Generator, Optional, Tuple, Union

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Module logger
# ---------------------------------------------------------------------------
logger = logging.getLogger("HOI.VideoLoader")


class VideoLoader:
    """
    Production-grade video ingestion component for the HOI Recognition Pipeline.

    Supports
    ────────
    • Video files  : MP4, AVI, MOV, MKV — any container OpenCV can decode.
    • Webcam streams: integer device index (0, 1, …) or numeric string ("0").

    Public API expected by run_pipeline.py
    ───────────────────────────────────────
    open_stream()               → None
    is_open()                   → bool
    is_opened()                 → bool          (alias for is_open)
    read_frame()                → (bool, ndarray | None)
    read_frames()               → Generator[ndarray]
    release()                   → None
    close_stream()              → None          (alias for release)
    get_fps()                   → float
    get_attribute(attr: int)    → float
    """

    # ------------------------------------------------------------------ #
    #  Construction                                                        #
    # ------------------------------------------------------------------ #

    def __init__(
        self,
        source: Union[str, int],
        target_resolution: Tuple[int, int] = (1280, 720),
    ) -> None:
        """
        Parameters
        ──────────
        source            : File path (str) or webcam index (int / numeric str).
        target_resolution : (width, height) every frame is resized to.
                            Defaults to 1280 × 720.
        """
        self.raw_source: Union[str, int] = source
        self.target_width: int = target_resolution[0]
        self.target_height: int = target_resolution[1]

        # cap is None until open_stream() succeeds.
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_file: bool = False

        # Validate + normalise; raises ValueError / FileNotFoundError on bad input.
        self.processed_source: Union[str, int] = self._validate_and_parse_source(source)

        logger.info(
            "[VideoLoader] Initialized | "
            f"Source: '{self.processed_source}' | "
            f"Target: {self.target_width}×{self.target_height}"
        )

    # ------------------------------------------------------------------ #
    #  Internal validation                                                 #
    # ------------------------------------------------------------------ #

    def _validate_and_parse_source(
        self,
        source: Union[str, int],
    ) -> Union[str, int]:
        """
        Validate and normalise the input source.

        Rules
        ─────
        • Pure int (not bool) → webcam index, returned as-is.
        • str that is all digits → webcam index, returned as int.
        • str that is a file path → normalised absolute path;
          raises FileNotFoundError if the file does not exist.
        • bool or anything else → raises ValueError.

        Returns the normalised source value.
        """
        # ── AUDIT-8: reject booleans before the int check ───────────────
        if isinstance(source, bool):
            raise ValueError(
                f"[VideoLoader] Boolean is not a valid source type. "
                f"Pass an integer index or a file-path string."
            )

        # ── Integer webcam index ─────────────────────────────────────────
        if isinstance(source, int):
            self.is_file = False
            logger.debug(f"[VideoLoader] Source parsed as webcam index: {source}")
            return source

        # ── String source ────────────────────────────────────────────────
        if isinstance(source, str):
            stripped = source.strip()

            # AUDIT-7: numeric string → webcam index
            if stripped.isdigit():
                index = int(stripped)
                self.is_file = False
                logger.debug(
                    f"[VideoLoader] Numeric string '{stripped}' parsed as webcam index {index}"
                )
                return index

            # File-path string
            normalized_path = os.path.abspath(stripped)

            if not os.path.exists(normalized_path):
                msg = f"[VideoLoader] Source file not found: '{normalized_path}'"
                logger.error(msg)
                raise FileNotFoundError(msg)

            self.is_file = True
            logger.debug(f"[VideoLoader] Source parsed as file path: '{normalized_path}'")
            return normalized_path

        # ── Unsupported type ─────────────────────────────────────────────
        raise ValueError(
            f"[VideoLoader] Unsupported source type: {type(source).__name__}. "
            f"Expected int or str."
        )

    # ------------------------------------------------------------------ #
    #  Stream lifecycle                                                    #
    # ------------------------------------------------------------------ #

    def open_stream(self) -> None:
        """
        Open the cv2.VideoCapture stream.

        On success  : self.cap is a valid, opened VideoCapture object.
        On failure  : self.cap remains None; RuntimeError is raised so the
                      caller (run_pipeline.py) can detect the failure via
                      is_open() or by catching the exception.
        """
        source_desc = (
            f"file '{self.processed_source}'"
            if self.is_file
            else f"webcam index {self.processed_source}"
        )
        logger.info(f"[VideoLoader] Opening stream — {source_desc} ...")

        self.cap = cv2.VideoCapture(self.processed_source)

        if not self.cap.isOpened():
            # Set cap to None so is_open() returns False immediately.
            self.cap = None
            msg = f"[VideoLoader] Failed to open stream: {source_desc}"
            logger.error(msg)
            raise RuntimeError(msg)

        # ── Log stream metadata ──────────────────────────────────────────
        input_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        input_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps     = self.get_fps()

        logger.info(
            "[VideoLoader] Stream opened successfully | "
            f"Native: {input_w}×{input_h} | "
            f"Target: {self.target_width}×{self.target_height} | "
            f"FPS: {fps:.2f} | "
            f"Type: {'File' if self.is_file else 'Webcam'}"
        )

    def is_open(self) -> bool:
        """
        Return True iff the VideoCapture is allocated and currently open.

        Safe to call at any point in the stream lifecycle, including before
        open_stream() or after release().
        """
        return self.cap is not None and self.cap.isOpened()

    def is_opened(self) -> bool:
        """
        Legacy compatibility alias for is_open().
        Retained for any caller using the older method name.
        """
        return self.is_open()

    # ------------------------------------------------------------------ #
    #  Stream metadata                                                     #
    # ------------------------------------------------------------------ #

    def get_fps(self) -> float:
        """
        Return the FPS of the source stream.

        Falls back to 29.97 if OpenCV reports 0 (common for some webcam
        drivers and certain container formats that omit the FPS header).
        """
        if self.cap is not None and self.cap.isOpened():
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            return float(fps) if fps > 0.0 else 29.97
        return 29.97

    def get_attribute(self, attribute: int) -> float:
        """
        Safe accessor for any cv2.CAP_PROP_* property.

        Returns 0.0 when the stream is not open rather than raising an
        exception — callers never need to guard this call themselves.

        Parameters
        ──────────
        attribute : One of the cv2.CAP_PROP_* integer constants.

        Returns
        ───────
        float property value, or 0.0 on failure.

        Previous failure mode (AUDIT-1 / AUDIT-5)
        ──────────────────────────────────────────
        An IndentationError caused the return statement to fall outside the
        method body, silently returning None.  The body is now uniformly
        indented at 8 spaces (one level inside the method).
        """
        if self.cap is None or not self.cap.isOpened():
            return 0.0
        try:
            return float(self.cap.get(attribute))
        except Exception as exc:
            logger.warning(f"[VideoLoader] get_attribute({attribute}) failed: {exc}")
            return 0.0

    # ------------------------------------------------------------------ #
    #  Frame extraction                                                    #
    # ------------------------------------------------------------------ #

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read the next frame from the stream.

        Return contract (AUDIT-2 / AUDIT-3)
        ────────────────────────────────────
        ALWAYS returns a two-element tuple:

            (True,  np.ndarray)   — valid frame
            (False, None)         — stream closed, EOF, or decode error

        This contract is unconditional — there is no code path that returns
        a single value, a three-element tuple, or raises an unhandled exception.

        Performance note (AUDIT-9)
        ──────────────────────────
        The resize operation is skipped entirely when the decoded frame
        already matches the target dimensions, avoiding an unnecessary
        buffer allocation on every frame for natively-matching streams.
        """
        # ── Guard: stream not open ───────────────────────────────────────
        if not self.is_open():
            logger.debug("[VideoLoader] read_frame() called on closed stream.")
            return False, None

        # ── Read from OpenCV ─────────────────────────────────────────────
        try:
            ret, frame = self.cap.read()
        except cv2.error as exc:
            logger.error(f"[VideoLoader] cv2.error during cap.read(): {exc}")
            return False, None
        except Exception as exc:
            logger.error(f"[VideoLoader] Unexpected error during cap.read(): {exc}")
            return False, None

        # ── EOF or decode failure ────────────────────────────────────────
        if not ret or frame is None:
            logger.debug("[VideoLoader] read_frame() — end of stream or decode failure.")
            return False, None

        # ── Resize only when dimensions differ (AUDIT-9) ─────────────────
        h, w = frame.shape[:2]
        if w != self.target_width or h != self.target_height:
            try:
                frame = cv2.resize(
                    frame,
                    (self.target_width, self.target_height),
                    interpolation=cv2.INTER_LINEAR,
                )
            except cv2.error as exc:
                logger.error(f"[VideoLoader] Frame resize failed: {exc}")
                # Return the unresized frame rather than None — the pipeline
                # can still process it; shape mismatch is less fatal than loss.
                return True, frame

        return True, frame

    def read_frames(self) -> Generator[np.ndarray, None, None]:
        """
        Generator that yields decoded frames until the stream is exhausted.

        Usage
        ─────
        for frame in video_loader.read_frames():
            process(frame)

        The generator terminates cleanly on EOF or stream failure — no
        StopIteration needs to be caught by the caller.
        """
        while True:
            success, frame = self.read_frame()
            if not success or frame is None:
                break
            yield frame

    # ------------------------------------------------------------------ #
    #  Resource cleanup                                                    #
    # ------------------------------------------------------------------ #

    def release(self) -> None:
        """
        Release the cv2.VideoCapture resource.

        Idempotent (AUDIT-6): safe to call multiple times — after the first
        call self.cap is set to None, so subsequent calls are no-ops.
        """
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception as exc:
                logger.warning(f"[VideoLoader] Exception during cap.release(): {exc}")
            finally:
                # Always clear the reference so is_open() returns False.
                self.cap = None
                logger.info("[VideoLoader] VideoCapture resource released.")
        else:
            logger.debug("[VideoLoader] release() called but cap is already None.")

    def close_stream(self) -> None:
        """
        Alias for release().
        Retained for backward compatibility with any caller using this name.
        """
        self.release()

    # ------------------------------------------------------------------ #
    #  Context manager support                                             #
    # ------------------------------------------------------------------ #

    def __enter__(self) -> "VideoLoader":
        """Support 'with VideoLoader(...) as vl:' usage."""
        self.open_stream()
        return self

    def __exit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Optional[object],
    ) -> None:
        """
        Always release resources on context exit (AUDIT-10).

        Logs any active exception before releasing so the error is not
        silently swallowed, then delegates to release().
        """
        if exc_type is not None:
            logger.error(
                f"[VideoLoader] Context exiting with exception "
                f"{exc_type.__name__}: {exc_val}"
            )
        self.release()

    # ------------------------------------------------------------------ #
    #  Repr                                                                #
    # ------------------------------------------------------------------ #

    def __repr__(self) -> str:
        state = "open" if self.is_open() else "closed"
        return (
            f"VideoLoader("
            f"source={self.processed_source!r}, "
            f"target={self.target_width}×{self.target_height}, "
            f"state={state})"
        )