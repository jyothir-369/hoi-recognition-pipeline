# ============================================================================
# ingestion/frame_extractor.py
# HOI Pipeline — Dataset Frame Extraction Module
# ============================================================================
# Reads a source CCTV video and writes every Nth frame as a high-fidelity
# JPEG image into a structured dataset directory, ready for manual keypoint
# annotation in CVAT or Roboflow.
#
# Design decisions:
#   - Temporal subsampling (modulo indexing) avoids near-duplicate frames
#     that would waste annotation budget and bias the training distribution.
#   - 95% JPEG quality preserves fine textures (finger skin, product labels)
#     critical for accurate 21-point hand pose annotation.
#   - Output filenames embed a zero-padded index for deterministic sorting
#     and easy batch import into annotation platforms.
# ============================================================================

import cv2
import yaml
import logging
import os
from typing import Dict, Any

logger = logging.getLogger(__name__)


# ============================================================================
# Internal helpers
# ============================================================================

def _load_config(config_path: str) -> Dict[str, Any]:
    """
    Parse the YAML configuration file at *config_path* and return its
    contents as a nested dictionary.

    Parameters
    ----------
    config_path : str
        Path to ``ingestion/stream_config.yaml``.

    Returns
    -------
    dict
        Parsed YAML content.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist.
    ValueError
        If the YAML file parses to None (empty file).
    yaml.YAMLError
        If the YAML is syntactically malformed.
    """
    if not os.path.isfile(config_path):
        raise FileNotFoundError(
            f"FrameExtractor: configuration file not found at '{config_path}'."
        )

    with open(config_path, "r", encoding="utf-8") as fh:
        config: Dict[str, Any] = yaml.safe_load(fh)

    if config is None:
        raise ValueError(
            f"FrameExtractor: YAML file '{config_path}' is empty."
        )

    return config


def _ensure_output_directory(directory_path: str) -> None:
    """
    Create *directory_path* and all intermediate parent directories if they
    do not already exist. Silently succeeds if the directory already exists.

    Parameters
    ----------
    directory_path : str
        Filesystem path to the output directory.
    """
    os.makedirs(directory_path, exist_ok=True)
    logger.debug("FrameExtractor: output directory verified — '%s'", directory_path)


# ============================================================================
# Public API
# ============================================================================

def extract_dataset_frames(video_path: str, config_path: str) -> Dict[str, Any]:
    """
    Extract every Nth frame from *video_path* and write each matching frame
    as a high-fidelity JPEG image into the configured output directory.

    The sampling interval N, the output directory, and the JPEG quality
    parameter are all read from the YAML file at *config_path*, making this
    function fully configurable without source code modifications.

    Parameters
    ----------
    video_path : str
        Path to the source video file (overrides ``stream.source_path`` in
        the config if explicitly provided; pass ``None`` to read from config).
    config_path : str
        Path to ``ingestion/stream_config.yaml``.

    Returns
    -------
    dict
        Extraction summary containing:
        - ``"frames_read"``     : total number of frames decoded from the video
        - ``"frames_saved"``    : number of frames written to disk
        - ``"output_directory"`` : filesystem path where images were saved
        - ``"sampling_interval"``: N value used for modulo indexing
        - ``"jpeg_quality"``     : JPEG quality parameter that was applied

    Raises
    ------
    FileNotFoundError
        If the video file or configuration file is missing.
    RuntimeError
        If OpenCV cannot open the video container.
    IOError
        If cv2.imwrite fails to write a frame to disk.
    """
    # ── 1. Parse configuration ────────────────────────────────────────────
    config: Dict[str, Any] = _load_config(config_path)
    stream_cfg: Dict[str, Any] = config.get("stream", {})

    # If video_path was not explicitly supplied by the caller, fall back
    # to the path declared in the YAML configuration file.
    if video_path is None:
        video_path = stream_cfg.get("source_path", "")

    if not video_path:
        raise ValueError(
            "FrameExtractor: no video_path provided and 'stream.source_path' "
            "is not set in the configuration file."
        )

    frame_sampling_interval: int = int(stream_cfg.get("frame_sampling_interval", 5))
    output_directory: str = str(stream_cfg.get("output_directory", "dataset/raw_frames"))
    jpeg_quality: int = int(stream_cfg.get("jpeg_quality", 95))

    # Clamp JPEG quality to the valid OpenCV range [0, 100].
    jpeg_quality = max(0, min(100, jpeg_quality))

    logger.info(
        "FrameExtractor starting | source=%s | interval=%d | output=%s | quality=%d",
        video_path,
        frame_sampling_interval,
        output_directory,
        jpeg_quality,
    )

    # ── 2. Validate input file ────────────────────────────────────────────
    if not os.path.isfile(video_path):
        raise FileNotFoundError(
            f"FrameExtractor: source video not found at '{video_path}'."
        )

    # ── 3. Prepare output directory ───────────────────────────────────────
    _ensure_output_directory(output_directory)

    # ── 4. Open video container ───────────────────────────────────────────
    capture: cv2.VideoCapture = cv2.VideoCapture(video_path)

    if not capture.isOpened():
        raise RuntimeError(
            f"FrameExtractor: cv2.VideoCapture failed to open '{video_path}'. "
            "Verify the file is a valid H.264 or MPEG-4 encoded container."
        )

    total_container_frames: int = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    native_fps: float = capture.get(cv2.CAP_PROP_FPS)

    logger.info(
        "Container opened | total_frames=%d | fps=%.2f",
        total_container_frames,
        native_fps,
    )

    # ── 5. Frame extraction loop ──────────────────────────────────────────
    # JPEG write parameters: enforce exactly 95% quality (configurable)
    # using cv2.IMWRITE_JPEG_QUALITY. The parameter list must contain an
    # even number of elements: [flag, value, flag, value, ...].
    jpeg_write_params = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]

    frames_read: int = 0
    frames_saved: int = 0

    try:
        while True:
            read_success: bool
            frame: Any

            read_success, frame = capture.read()

            # End-of-stream or corrupt read — terminate extraction loop.
            if not read_success or frame is None:
                logger.info(
                    "FrameExtractor: end-of-stream at frame index %d.", frames_read
                )
                break

            # ── Modulo index check ────────────────────────────────────────
            # Only write the frame if its index is evenly divisible by the
            # sampling interval. This produces a temporally uniform subset
            # of the video without consecutive near-duplicate frames.
            if frames_read % frame_sampling_interval == 0:
                # Build zero-padded filename for deterministic sorting.
                # Five-digit padding supports videos up to ~99,999 saved frames.
                output_filename: str = f"mall_frame_{frames_saved:05d}.jpg"
                output_path: str = os.path.join(output_directory, output_filename)

                # Write the frame matrix to disk at the configured quality.
                write_success: bool = cv2.imwrite(
                    output_path, frame, jpeg_write_params
                )

                if not write_success:
                    raise IOError(
                        f"FrameExtractor: cv2.imwrite failed to write frame "
                        f"{frames_read} to '{output_path}'. Check disk space "
                        f"and write permissions on '{output_directory}'."
                    )

                frames_saved += 1

                # Log progress every 50 saved frames to avoid log flooding.
                if frames_saved % 50 == 0:
                    logger.info(
                        "FrameExtractor progress | frames_read=%d | frames_saved=%d",
                        frames_read,
                        frames_saved,
                    )

            frames_read += 1

    except (IOError, RuntimeError):
        # Re-raise storage and runtime errors after releasing capture handle.
        raise

    except Exception as exc:
        logger.exception(
            "FrameExtractor: unexpected error at frame index %d — %s",
            frames_read,
            exc,
        )
        raise

    finally:
        # Always release the VideoCapture handle to free the OS file descriptor.
        capture.release()
        logger.info("FrameExtractor: VideoCapture handle released.")

    # ── 6. Build and return extraction summary ────────────────────────────
    summary: Dict[str, Any] = {
        "frames_read": frames_read,
        "frames_saved": frames_saved,
        "output_directory": os.path.abspath(output_directory),
        "sampling_interval": frame_sampling_interval,
        "jpeg_quality": jpeg_quality,
    }

    logger.info(
        "FrameExtractor complete | frames_read=%d | frames_saved=%d | "
        "saved_to='%s'",
        frames_read,
        frames_saved,
        summary["output_directory"],
    )

    print(
        f"\n[FrameExtractor] Extraction complete.\n"
        f"  Frames read       : {frames_read}\n"
        f"  Frames saved      : {frames_saved}\n"
        f"  Sampling interval : every {frame_sampling_interval} frames\n"
        f"  JPEG quality      : {jpeg_quality}%\n"
        f"  Output directory  : {summary['output_directory']}\n"
    )

    return summary


# ============================================================================
# CLI entry point
# ============================================================================

if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    _config_path: str = os.path.join(
        os.path.dirname(__file__), "stream_config.yaml"
    )

    # Allow overriding the video source path via command line argument.
    _video_path: str = sys.argv[1] if len(sys.argv) > 1 else None

    extract_dataset_frames(video_path=_video_path, config_path=_config_path)