"""Typed config loading.

Design: a dataclass *schema* (types + defaults) is merged with a YAML file and then with
command-line overrides. The schema catches typos like `reward.lam_qq=1` immediately
instead of silently ignoring them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


@dataclass
class ProjectCfg:
    name: str = "voicebill"
    phase: int = 0


@dataclass
class PathsCfg:
    data_dir: str = "data"
    runs_dir: str = "runs"


@dataclass
class ModelsCfg:
    asr: str | None = None
    tts: str | None = None
    llm_policy: str | None = None
    embedding: str | None = None
    ocr: str | None = None
    serving: str | None = None


@dataclass
class RewardCfg:
    r_correct: float = 5.0
    w_wrong_drug: float = 10.0
    w_wrong_strength: float = 6.0
    w_wrong_quantity: float = 3.0
    w_split_error: float = 3.0
    lam_q: float = 0.3
    lam_l: float = 0.05
    lam_f: float = 2.0
    lam_m: float = 4.0


@dataclass
class TrackingCfg:
    backend: str = "mlflow"
    experiment: str = "voicebill"
    uri: str = "sqlite:///runs/mlflow.db"


@dataclass
class Config:
    project: ProjectCfg = field(default_factory=ProjectCfg)
    seed: int = 42
    paths: PathsCfg = field(default_factory=PathsCfg)
    models: ModelsCfg = field(default_factory=ModelsCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    tracking: TrackingCfg = field(default_factory=TrackingCfg)


def load_config(
    path: str | Path = DEFAULT_CONFIG, overrides: list[str] | None = None
) -> DictConfig:
    """Load YAML on top of the schema, then apply dotted overrides like ["seed=7"].

    Later sources win: schema defaults < YAML file < overrides.
    """
    schema = OmegaConf.structured(Config)
    from_file = OmegaConf.load(path)
    from_cli = OmegaConf.from_dotlist(overrides or [])
    return OmegaConf.merge(schema, from_file, from_cli)  # type: ignore[return-value]
