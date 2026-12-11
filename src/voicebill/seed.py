"""Reproducibility: one function that seeds every random number generator we use."""

from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int) -> None:
    """Seed Python's `random`, NumPy, and (if installed) PyTorch."""
    # 1. Python's built-in generator (used for shuffling, sampling templates, etc.)
    random.seed(seed)

    # 2. NumPy's global generator. It keeps its own state, separate from `random`.
    np.random.seed(seed)

    # 3. PyTorch has its own generators too (CPU and every GPU). torch is not installed
    #    yet, so this must be optional: if the import fails we simply skip it.
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    # Note: PYTHONHASHSEED is read once when Python starts, so setting it here would be
    # too late. To control it, set it in the shell BEFORE launching, e.g.
    #   $env:PYTHONHASHSEED = "0"; python scripts/smoke_run.py
