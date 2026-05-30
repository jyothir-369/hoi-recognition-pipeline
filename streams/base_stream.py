# ============================================================================
# streams/base_stream.py
# HOI Pipeline — Abstract Inference Stream Interface
# ============================================================================
# Defines the mandatory interface contract that all downstream inference
# stream modules (HandStream, ObjectStream, and any future streams) must
# conform to. By inheriting from abc.ABC and decorating each method with
# @abc.abstractmethod, Python's runtime enforces that every concrete
# subclass provides a complete implementation before instantiation.
#
# This contract enables:
#   - Safe swapping of inference backends (MediaPipe → YOLOv8-Pose) without
#     modifying pipeline/fusion_engine.py.
#   - Independent unit testing of each stream in isolation.
#   - Clean dependency inversion: the fusion layer depends on this abstract
#     interface, not on any concrete model library.
# ============================================================================

import abc
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class BaseStream(abc.ABC):
    """
    Abstract base class defining the mandatory three-method interface that
    all inference stream modules in the HOI pipeline must implement.

    Concrete subclasses
    -------------------
    - ``streams.hand_stream.HandStream``   — MediaPipe kinematic tracker
    - ``streams.object_stream.ObjectStream`` — YOLOv8 spatial detector

    Subclass contract
    -----------------
    Every subclass must provide complete, non-trivial implementations of:

    1. ``load_model()``        — Validate weights, allocate GPU/CPU context.
    2. ``process_frame()``     — Run forward inference on a single frame.
    3. ``get_results()``       — Return the latest inference output tensor.

    The pipeline orchestrator (``pipeline/run_pipeline.py``) calls these
    methods in this exact order per frame, so the three-method sequence
    forms an implicit per-frame state machine.
    """

    def __init__(self) -> None:
        # Subclasses may extend __init__ but must call super().__init__()
        # to ensure the is_loaded flag is always present.
        self._is_loaded: bool = False
        logger.debug("%s instance created (model not yet loaded).", self.__class__.__name__)

    # ------------------------------------------------------------------
    # Abstract interface — all three methods MUST be implemented
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def load_model(self) -> None:
        """
        Validate model weight files, allocate inference context (CPU or GPU
        memory), and initialise all internal state variables required before
        frame processing can begin.

        Implementations should set ``self._is_loaded = True`` upon success
        and raise an appropriate exception on failure so the pipeline
        orchestrator can abort cleanly rather than silently processing frames
        through an uninitialised model.

        Raises
        ------
        FileNotFoundError
            If a required model weight file is missing from disk.
        RuntimeError
            If the inference backend fails to initialise.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__}.load_model() must be implemented."
        )

    @abc.abstractmethod
    def process_frame(self, frame_matrix: Any) -> None:
        """
        Execute one forward inference pass on *frame_matrix* and cache the
        resulting output tensor or structured detection array internally.

        Results are intentionally cached rather than returned directly so
        that the caller can invoke ``get_results()`` at any point after this
        call, decoupling inference timing from result consumption timing.

        Parameters
        ----------
        frame_matrix : numpy.ndarray
            A single video frame as a NumPy array. The expected channel
            order depends on the concrete subclass:

            - ``HandStream.process_frame(frame_rgb)``  — expects RGB
            - ``ObjectStream.process_frame(frame_bgr)`` — expects BGR

        Raises
        ------
        RuntimeError
            If ``load_model()`` has not been called prior to this method.
        ValueError
            If *frame_matrix* is None or has an unexpected shape.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__}.process_frame() must be implemented."
        )

    @abc.abstractmethod
    def get_results(self) -> Optional[Any]:
        """
        Return the most recently cached inference output.

        The return type is subclass-specific:

        - ``HandStream.get_results()``   — returns a list of MediaPipe
          ``NormalizedLandmarkList`` objects, one per detected hand.
        - ``ObjectStream.get_results()`` — returns a list of detection
          dictionaries with keys ``x1, y1, x2, y2, class_id, label, conf``.

        Returns ``None`` if no valid inference result is available
        (e.g. no hand detected in the current frame, or ``process_frame()``
        has not yet been called).

        Returns
        -------
        list or None
            Latest inference results, or None if unavailable.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__}.get_results() must be implemented."
        )

    # ------------------------------------------------------------------
    # Shared utility methods available to all subclasses
    # ------------------------------------------------------------------

    def is_loaded(self) -> bool:
        """
        Return True if ``load_model()`` has been called successfully and
        the stream is ready to process frames.
        """
        return self._is_loaded

    def _assert_model_loaded(self) -> None:
        """
        Guard helper that raises ``RuntimeError`` if the model has not been
        loaded yet. Call at the top of ``process_frame()`` implementations
        to produce a clear, actionable error message.
        """
        if not self._is_loaded:
            raise RuntimeError(
                f"{self.__class__.__name__}.process_frame() called before "
                f"load_model(). Always call load_model() during pipeline "
                f"initialisation before entering the frame loop."
            )

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"loaded={self._is_loaded})"
        )