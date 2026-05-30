# ============================================================================
# renderer/video_writer.py
# Version : 5.1 — Windows Ultra-Stable (MJPG + AVI)
# ============================================================================

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

import cv2
import numpy as np

logger = logging.getLogger("HOI.VideoWriter")

# Most reliable combo on Windows with standard OpenCV
_FOURCC_STR:    str = "MJPG"
_CONTAINER_EXT: str = ".avi"
_FOURCC:        int = cv2.VideoWriter_fourcc(*_FOURCC_STR)

_MIN_VALID_BYTES: int = 100 * 1024   # 100 KB


class VideoWriterWrapper:
    """Ultra-stable AVI/MJPG writer for Windows - avoids all H.264 issues."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.writer:          Optional[cv2.VideoWriter] = None
        self._output_path:    Optional[str]             = None
        self._fps:            Optional[float]           = None
        self._width:          Optional[int]             = None
        self._height:         Optional[int]             = None
        self._frames_written: int                       = 0

        logger.info(f"[VideoWriter] v5.1 Windows Stable | codec=MJPG | container=.avi")

    def setup_writer(self, output_path: str, fps: float, width: int, height: int) -> bool:
        if fps <= 0 or width <= 0 or height <= 0:
            logger.error(f"[VideoWriter] Invalid params: fps={fps}, size={width}x{height}")
            return False

        # Force .avi
        abs_path = os.path.abspath(output_path)
        base, _ = os.path.splitext(abs_path)
        final_path = base + _CONTAINER_EXT

        if abs_path != final_path:
            logger.info(f"[VideoWriter] Forced .avi: {abs_path} → {final_path}")

        os.makedirs(os.path.dirname(final_path), exist_ok=True)

        try:
            writer = cv2.VideoWriter(
                final_path, _FOURCC, float(fps), (int(width), int(height)), isColor=True
            )
        except Exception as e:
            logger.error(f"[VideoWriter] Creation failed: {e}")
            return False

        if not writer.isOpened():
            writer.release()
            logger.error("[VideoWriter] Failed to open MJPG writer")
            return False

        self.writer = writer
        self._output_path = final_path
        self._fps = float(fps)
        self._width = int(width)
        self._height = int(height)
        self._frames_written = 0

        logger.info(f"[VideoWriter] ✅ Opened: {final_path} | {width}x{height} @ {fps:.2f} FPS")
        return True

    def write_frame(self, frame: np.ndarray) -> bool:
        if self.writer is None or not self.writer.isOpened():
            return False

        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return False

        # Sanitize frame
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        elif frame.ndim != 3 or frame.shape[2] != 3:
            return False

        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)

        # Resize if needed
        h, w = frame.shape[:2]
        if w != self._width or h != self._height:
            frame = cv2.resize(frame, (self._width, self._height), interpolation=cv2.INTER_LINEAR)

        try:
            self.writer.write(frame)
            self._frames_written += 1
            return True
        except Exception:
            return False

    def release_stream(self) -> None:
        if self.writer is None:
            return
        try:
            self.writer.release()
        except Exception:
            pass
        finally:
            self.writer = None

        if self._output_path and os.path.exists(self._output_path):
            size_mb = os.path.getsize(self._output_path) / (1024*1024)
            logger.info(f"[VideoWriter] Finalized → {size_mb:.2f} MB | {self._frames_written} frames | {self._output_path}")

    def __enter__(self): return self
    def __exit__(self, *args): self.release_stream()
    def __del__(self): self.release_stream()

    @property
    def frames_written(self) -> int: return self._frames_written
    @property
    def output_path(self) -> Optional[str]: return self._output_path