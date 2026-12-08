"""These tests FAIL until you implement voicebill.seed.set_seed. Make them pass."""

import random

import numpy as np

from voicebill.seed import set_seed


def _draw():
    return random.random(), float(np.random.rand())


def test_same_seed_gives_same_numbers():
    set_seed(123)
    first = _draw()
    set_seed(123)
    second = _draw()
    assert first == second


def test_different_seed_gives_different_numbers():
    set_seed(1)
    a = _draw()
    set_seed(2)
    b = _draw()
    assert a != b


def test_works_without_torch_installed():
    # Must not raise even though torch is absent in Phase 0.
    set_seed(0)
