"""Reproducibility: one function that seeds every random number generator we use.

>>> YOUR TASK (Phase 0): implement set_seed. See tests/test_seed.py for what it must satisfy.
"""

from __future__ import annotations


def set_seed(seed: int) -> None:
    """Seed Python's `random`, NumPy, and (if installed) PyTorch.

    Hints:
      * `import random` -> random.seed(...)
      * NumPy has its own generator: np.random.seed(...)
      * torch is NOT installed yet and must stay optional. Wrap the import in
        try/except ImportError, and inside it seed torch.manual_seed(...) and
        torch.cuda.manual_seed_all(...).
      * Bonus (think about why): os.environ["PYTHONHASHSEED"] only affects NEW
        interpreter processes. Setting it here is not enough on its own. Add a
        comment saying what you'd do instead.
    """
    raise NotImplementedError("Phase 0 exercise: implement set_seed")
