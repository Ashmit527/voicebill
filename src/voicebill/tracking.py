"""Thin wrapper around MLflow so the rest of the code never imports mlflow directly.

If we ever switch to Weights & Biases, only this file changes.
Every run automatically records: the full resolved config, the seed, and the git commit.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import mlflow
from omegaconf import DictConfig, OmegaConf

from voicebill.config import REPO_ROOT


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _flatten(cfg: DictConfig) -> dict[str, str]:
    flat = OmegaConf.to_container(cfg, resolve=True)
    out: dict[str, str] = {}

    def walk(prefix: str, node: object) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(f"{prefix}.{k}" if prefix else str(k), v)
        else:
            out[prefix] = str(node)

    walk("", flat)
    return out


@contextmanager
def start_run(cfg: DictConfig, run_name: str | None = None) -> Iterator[mlflow.ActiveRun]:
    """Context manager: `with start_run(cfg, "my-run") as run: mlflow.log_metric(...)`."""
    (REPO_ROOT / cfg.paths.runs_dir).mkdir(parents=True, exist_ok=True)
    uri = cfg.tracking.uri
    if uri.startswith("sqlite:///") and not Path(uri.removeprefix("sqlite:///")).is_absolute():
        uri = f"sqlite:///{(REPO_ROOT / uri.removeprefix('sqlite:///')).as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg.tracking.experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(_flatten(cfg))
        mlflow.set_tag("git_commit", _git_commit())
        yield run
