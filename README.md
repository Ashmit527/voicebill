# VoiceBill: reliable voice billing for pharmacies with a learned safety layer

> **Status: Phase 0 (setup).** Results, architecture diagram and demo GIF will be added as phases complete.

A pharmacist dictates a whole bill in one sentence, often in code-mixed Hindi-English. Speech recognition
mishears drug names and strengths, and a wrong medicine on a bill is serious. This project builds an agent that
decides, per item, whether to **commit**, **look up** the catalogue, or **ask** the pharmacist, and asks only
when the risk justifies the interruption. The decision policy is a small LLM trained with SFT and RL.

## Planned architecture

```
audio / handwritten list
        |
  transcribe (ASR) / OCR  ->  detect_order  ->  split_items  ->  decide_per_item (policy LLM)
                                                                    |  COMMIT / LOOKUP / ASK / IGNORE
                                                              tools: catalogue, customer memory, ask_user
                                                                    |
                                                              finalize_bill  ->  FastAPI  ->  billing app
```

(A proper diagram replaces this in Phase 12.)

## Important limitation (read this first)

All data is **synthetic** (text-to-speech, simulated noise, synthetic handwriting and customers) plus public
datasets. No real recordings or real shop data were used. **Results on synthetic data will overstate real-world
performance; the synthetic-to-real gap is a known limitation.** Held-out voices, TTS engine, noise sources and
SNR levels are used to reduce, not remove, this risk.

## Setup (Windows, PowerShell)

Python 3.11 is required. The virtual environment lives **outside** the repo (the repo sits in OneDrive, which
would try to sync thousands of package files).

```powershell
pip install uv
uv venv "$HOME\.venvs\voicebill" --python 3.11
& "$HOME\.venvs\voicebill\Scripts\Activate.ps1"
uv pip install -e ".[dev]"
```

## Run the checks

```powershell
pytest                                  # unit tests
ruff check .                            # lint
python scripts/smoke_run.py seed=7      # config -> seed -> tracking plumbing
mlflow ui --backend-store-uri sqlite:///runs/mlflow.db   # browse runs at http://127.0.0.1:5000
```

## Repository layout

| Path | Purpose |
|---|---|
| `src/voicebill/` | Importable library code (config, seeding, tracking, later: agent, simulator, reward) |
| `configs/` | YAML configs; every run logs the resolved config |
| `scripts/` | Runnable entry points (data generation, bank builder, training, eval) |
| `tests/` | pytest unit tests |
| `data/` | Generated/downloaded data. **Git-ignored**; scripts recreate it |
| `notebooks/` | Exploration only |
| `api/`, `demo/` | FastAPI service and Gradio/Streamlit demo (later phases) |
| `docs/` | `learning-log.md` and design notes |

## Roadmap

Phases 0-12: setup, catalogue + text generator, ASR bank, LangGraph skeleton, simulator + reward, ASR adaptation,
SFT, RL (GRPO/DPO/PPO), customer memory, handwriting reader, efficient serving, FastAPI + Docker, final evaluation.
Details in [CLAUDE.md](CLAUDE.md).
