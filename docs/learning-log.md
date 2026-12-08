# Learning log

One section per phase: concepts covered, decisions and why, mistakes and fixes, docs to read.

---

## Phase 0: Setup

### Concepts covered
- **Virtual environment**: an isolated Python install per project so dependency versions don't clash.
  We use `uv` (fast pip/venv replacement) and Python 3.11.
- **src layout + editable install** (`pip install -e .`): code in `src/voicebill/` is importable from anywhere
  (tests, scripts) and edits take effect immediately, with no `sys.path` hacks.
- **Config management**: behaviour lives in YAML, not in code. A dataclass *schema* validates it, and CLI overrides
  (`seed=7`) layer on top. Precedence: schema defaults < YAML < CLI.
- **Reproducibility**: fixed seeds, resolved config and git commit logged with every run.
- **Experiment tracking**: MLflow (local, SQLite backend) records params, metrics, and the commit per run.
- **Logging vs print**: leveled, timestamped, filterable.
- **Unit tests (pytest)** and **linting (ruff)**.
- **Git hygiene**: `.gitignore` for data/weights/secrets; small commits; feature branches.

### Key decisions and why
| Decision | Why |
|---|---|
| Python 3.11 via uv | Best wheel support for torch/vLLM/TRL/LangGraph; 3.13/3.14 on this machine are too new for some ML libs |
| venv outside OneDrive | OneDrive syncs every file; a venv has tens of thousands |
| OmegaConf + dataclass schema (not Hydra yet) | Smaller to learn, catches key typos; Hydra can be added later if we need multi-run sweeps |
| MLflow, local SQLite | No account needed, runs offline, widely recognised; wrapped in `tracking.py` so W&B is a one-file swap |
| Heavy deps deferred | torch/transformers/langgraph are added in the phase that needs them, after a model comparison |
| Hardware: GTX 1650 Ti (4 GB) + Colab/Kaggle | Local = dev and small tests; training/serving benchmarks go to a notebook GPU. All model choices must respect this |

### Mistakes and fixes
- `uv venv --python 3.11` first failed with "Missing expected target directory for Python minor version link".
  Fix: re-ran with `UV_PYTHON_INSTALL_DIR` pointing to a folder outside `AppData\Roaming` and `--managed-python`.
- Ruff flagged two lines over 100 chars; wrapped them.

### Docs to read
- uv: https://docs.astral.sh/uv/
- OmegaConf structured configs: https://omegaconf.readthedocs.io/en/latest/structured_config.html
- MLflow tracking: https://mlflow.org/docs/latest/ml/tracking/
- pytest: https://docs.pytest.org/en/stable/getting-started.html
- Python logging HOWTO: https://docs.python.org/3/howto/logging.html
- Pro Git (branching chapter): https://git-scm.com/book/en/v2/Git-Branching-Branches-in-a-Nutshell
