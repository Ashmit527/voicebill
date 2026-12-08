"""Smoke test of the Phase 0 plumbing: config -> seed -> logging -> experiment tracking.

Usage:  python scripts/smoke_run.py seed=7 reward.lam_q=0.5
"""

from __future__ import annotations

import sys

import mlflow
import numpy as np

from voicebill.config import load_config
from voicebill.logging_utils import get_logger
from voicebill.seed import set_seed
from voicebill.tracking import start_run

log = get_logger("smoke")


def main(overrides: list[str]) -> None:
    cfg = load_config(overrides=overrides)
    set_seed(cfg.seed)
    log.info("seed=%d lam_q=%.2f", cfg.seed, cfg.reward.lam_q)

    with start_run(cfg, run_name="phase0-smoke") as run:
        for step in range(5):
            # Fake "learning curve" so you can see a chart in the MLflow UI.
            loss = 1.0 / (step + 1) + 0.01 * np.random.rand()
            mlflow.log_metric("fake_loss", float(loss), step=step)
        log.info("logged run %s", run.info.run_id)


if __name__ == "__main__":
    main(sys.argv[1:])
