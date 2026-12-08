import pytest
from omegaconf.errors import ConfigKeyError

from voicebill.config import load_config


def test_defaults_load():
    cfg = load_config()
    assert cfg.seed == 42
    assert cfg.models.asr is None  # models are undecided in Phase 0


def test_override_wins_over_file():
    cfg = load_config(overrides=["seed=7", "reward.lam_q=0.9"])
    assert cfg.seed == 7
    assert cfg.reward.lam_q == 0.9


def test_typo_in_key_is_rejected():
    with pytest.raises(ConfigKeyError):
        load_config(overrides=["reward.lam_qq=1"])


def test_severity_ordering_is_sane():
    r = load_config().reward
    assert r.w_wrong_drug > r.w_wrong_strength > r.w_wrong_quantity
