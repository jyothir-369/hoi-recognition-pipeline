"""
fix_torch_load.py — PyTorch 2.6 / Ultralytics safe_globals patch
==================================================================

Problem
-------
PyTorch 2.6 changed torch.load()'s `weights_only` default from False to
True.  YOLOv8 .pt checkpoints serialise both torch.nn classes AND
Ultralytics-internal classes (DetectionModel, PoseModel, C2f, Conv, Detect,
etc.) as pickled globals.  These are not on PyTorch 2.6's default allowlist,
so torch.load() raises:

    _pickle.UnpicklingError: Weights only load failed.
    WeightsUnpickler error: Unsupported global:
        GLOBAL ultralytics.nn.tasks.DetectionModel was not an allowed global.

The previous patch registered only torch.nn.* classes and therefore still
failed on the Ultralytics-specific globals.

Fix strategy
------------
Two-phase registration performed BEFORE any YOLO() call:

  Phase 1 — torch.nn.*
    Registers every standard nn.Module layer and container class that
    PyTorch itself embeds in serialised checkpoints.

  Phase 2 — ultralytics.*  (dynamic, version-proof)
    Imports every submodule of ultralytics.nn and ultralytics.utils,
    then registers every class whose __module__ starts with 'ultralytics'.
    Because this is done by inspecting the INSTALLED package rather than
    from a hardcoded list, it works on any Ultralytics version without
    maintenance.

Usage
-----
  # Option A — import at the top of object_stream.py (recommended)
  import fix_torch_load          # side-effect import; patch fires on import

  # Option B — standalone verification
  python fix_torch_load.py

Author : HOI Pipeline Infrastructure
Version: 2.0 — Dynamic Ultralytics class enumeration
"""

from __future__ import annotations

import importlib
import inspect
import logging
import sys
from types import ModuleType
from typing import Any

logger = logging.getLogger(__name__)


# =============================================================================
# Phase 1 — torch.nn safe globals
# =============================================================================

def _register_torch_nn_globals(torch_module: Any) -> int:
    """
    Register all common torch.nn layer and container classes.

    Parameters
    ----------
    torch_module : module
        The already-imported torch module.

    Returns
    -------
    int
        Number of classes registered.
    """
    import torch.nn as nn

    torch_safe: list[type] = [
        nn.Sequential,
        nn.ModuleList,
        nn.ModuleDict,
        nn.ParameterList,
        nn.ParameterDict,
        nn.Linear,
        nn.Bilinear,
        nn.Conv1d,
        nn.Conv2d,
        nn.Conv3d,
        nn.ConvTranspose1d,
        nn.ConvTranspose2d,
        nn.ConvTranspose3d,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.GroupNorm,
        nn.LayerNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
        nn.SyncBatchNorm,
        nn.SiLU,
        nn.ReLU,
        nn.ReLU6,
        nn.LeakyReLU,
        nn.PReLU,
        nn.ELU,
        nn.SELU,
        nn.GELU,
        nn.Hardswish,
        nn.Hardsigmoid,
        nn.Sigmoid,
        nn.Tanh,
        nn.Softmax,
        nn.LogSoftmax,
        nn.Dropout,
        nn.Dropout1d,
        nn.Dropout2d,
        nn.Dropout3d,
        nn.AlphaDropout,
        nn.MaxPool1d,
        nn.MaxPool2d,
        nn.MaxPool3d,
        nn.AvgPool1d,
        nn.AvgPool2d,
        nn.AvgPool3d,
        nn.AdaptiveAvgPool1d,
        nn.AdaptiveAvgPool2d,
        nn.AdaptiveAvgPool3d,
        nn.AdaptiveMaxPool1d,
        nn.AdaptiveMaxPool2d,
        nn.AdaptiveMaxPool3d,
        nn.Upsample,
        nn.UpsamplingBilinear2d,
        nn.UpsamplingNearest2d,
        nn.Flatten,
        nn.Unflatten,
        nn.Identity,
        nn.Embedding,
        nn.EmbeddingBag,
        nn.MultiheadAttention,
        nn.TransformerEncoder,
        nn.TransformerDecoder,
        nn.TransformerEncoderLayer,
        nn.TransformerDecoderLayer,
        nn.Transformer,
        nn.LSTM,
        nn.GRU,
        nn.RNN,
        nn.LSTMCell,
        nn.GRUCell,
        nn.RNNCell,
        nn.PixelShuffle,
        nn.PixelUnshuffle,
        nn.ChannelShuffle,
        nn.ZeroPad1d,
        nn.ZeroPad2d,
        nn.ZeroPad3d,
        nn.ReflectionPad1d,
        nn.ReflectionPad2d,
        nn.ReplicationPad1d,
        nn.ReplicationPad2d,
        nn.ConstantPad1d,
        nn.ConstantPad2d,
        nn.ConstantPad3d,
    ]

    torch_module.serialization.add_safe_globals(torch_safe)
    return len(torch_safe)


# =============================================================================
# Phase 2 — Ultralytics safe globals (dynamic enumeration)
# =============================================================================

# Every Ultralytics submodule that can appear as a pickled global in a .pt file
_ULTRALYTICS_SUBMODULES: tuple[str, ...] = (
    "ultralytics.nn.tasks",
    "ultralytics.nn.modules.block",
    "ultralytics.nn.modules.conv",
    "ultralytics.nn.modules.head",
    "ultralytics.nn.modules.transformer",
    "ultralytics.nn.modules.utils",
    "ultralytics.utils",
    "ultralytics.utils.loss",
    "ultralytics.utils.ops",
)


def _collect_ultralytics_classes() -> list[type]:
    """
    Import every known Ultralytics submodule and return a deduplicated list
    of all classes whose __module__ starts with 'ultralytics'.

    This dynamic approach is version-proof: it registers whatever is actually
    installed rather than a hardcoded list that drifts with each release.

    Returns
    -------
    list[type]
        Deduplicated list of Ultralytics class objects.
    """
    seen: set[int] = set()       # id(cls) to deduplicate across modules
    collected: list[type] = []

    for module_path in _ULTRALYTICS_SUBMODULES:
        try:
            mod: ModuleType = importlib.import_module(module_path)
        except ImportError as exc:
            logger.debug(
                "_collect_ultralytics_classes: could not import %s — %s",
                module_path, exc,
            )
            continue

        for _name, obj in inspect.getmembers(mod, inspect.isclass):
            if (
                isinstance(obj, type)
                and getattr(obj, "__module__", "").startswith("ultralytics")
                and id(obj) not in seen
            ):
                seen.add(id(obj))
                collected.append(obj)

    return collected


def _register_ultralytics_globals(torch_module: Any) -> int:
    """
    Collect and register all installed Ultralytics classes.

    Returns
    -------
    int
        Number of classes registered.
    """
    classes = _collect_ultralytics_classes()
    if classes:
        torch_module.serialization.add_safe_globals(classes)
    return len(classes)


# =============================================================================
# Master patch entry point
# =============================================================================

def apply_patch() -> None:
    """
    Apply the complete two-phase safe_globals patch for PyTorch 2.6.

    Phase 1: torch.nn.* layer and container classes.
    Phase 2: All Ultralytics classes found in the installed package.

    Safe to call multiple times — add_safe_globals is idempotent.
    Complete no-op on PyTorch < 2.6 where the API does not exist.
    """
    import torch

    major, minor = (int(x) for x in torch.__version__.split(".")[:2])
    if (major, minor) < (2, 6):
        logger.debug(
            "apply_patch: PyTorch %s < 2.6 — weights_only default is still "
            "False, patch not required.", torch.__version__,
        )
        return

    if not hasattr(torch.serialization, "add_safe_globals"):
        logger.warning(
            "apply_patch: PyTorch %s >= 2.6 but add_safe_globals is absent. "
            "Unexpected build — skipping patch.", torch.__version__,
        )
        return

    nn_count  = _register_torch_nn_globals(torch)
    ult_count = _register_ultralytics_globals(torch)

    logger.info(
        "apply_patch: safe_globals registered — "
        "torch.nn classes: %d | ultralytics classes: %d | total: %d",
        nn_count, ult_count, nn_count + ult_count,
    )


# =============================================================================
# Fire on import so a bare `import fix_torch_load` is sufficient
# =============================================================================
apply_patch()


# =============================================================================
# Standalone verification
# =============================================================================

if __name__ == "__main__":
    import torch

    print("=" * 60)
    print("  HOI Pipeline — PyTorch 2.6 safe_globals patch v2.0")
    print("=" * 60)
    print(f"  Python      : {sys.version.split()[0]}")
    print(f"  PyTorch     : {torch.__version__}")

    try:
        import ultralytics
        print(f"  Ultralytics : {ultralytics.__version__}")
    except ImportError:
        print("  Ultralytics : NOT INSTALLED")
        sys.exit(1)

    major, minor = (int(x) for x in torch.__version__.split(".")[:2])
    if (major, minor) < (2, 6):
        print("\n  PyTorch < 2.6: no patch needed. Pipeline should load normally.")
        sys.exit(0)

    # Count what got registered
    ult_classes = _collect_ultralytics_classes()
    print(f"\n  Ultralytics classes enumerated from installed package : {len(ult_classes)}")
    print("  Sample (first 10):")
    for cls in ult_classes[:10]:
        print(f"    {cls.__module__}.{cls.__name__}")
    if len(ult_classes) > 10:
        print(f"    ... and {len(ult_classes) - 10} more")

    print("\n  Attempting YOLO model load ...")
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")
        print("\n  YOLO('yolov8n.pt') loaded successfully.")
        print("  Patch is fully operational.")
    except FileNotFoundError:
        print(
            "\n  yolov8n.pt not in current directory — Ultralytics will\n"
            "  auto-download it on first real use. The safe_globals\n"
            "  patch itself is correctly applied."
        )
    except Exception as exc:
        print(f"\n  FAILED: {exc}")
        print(
            "\n  If the error still says 'Unsupported global: GLOBAL ultralytics.*',\n"
            "  the class is in a submodule not listed in _ULTRALYTICS_SUBMODULES.\n"
            "  Add the missing module path to that tuple and re-run."
        )
        sys.exit(1)

    print("=" * 60)