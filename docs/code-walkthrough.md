# Code walkthrough (Phase 0), line by line

Read this when I'm not around. Each section = one file: **what it's for**, then the code, then what each part means.
Start with section 0 (words you'll see everywhere), then follow the order below.

Order: 0 Vocabulary -> 1 seed.py (YOUR exercise) -> 2 test_seed.py -> 3 default.yaml -> 4 config.py
-> 5 test_config.py -> 6 logging_utils.py -> 7 tracking.py -> 8 smoke_run.py -> 9 pyproject.toml
-> 10 .gitignore -> 11 Daily commands

---

## 0. Vocabulary

| Word | Plain meaning |
|---|---|
| **import** | "Bring in code written elsewhere." `import random` brings Python's random-number tools. |
| **function (`def`)** | A named recipe. `def add(a, b): return a + b`. You call it: `add(2, 3)` gives 5. |
| **type hint** | `seed: int` means "seed should be an integer". `-> None` means "returns nothing". Python does not enforce these. They are notes for humans and tools. |
| **dataclass** | A short way to define a bag of named fields with types and defaults. |
| **docstring** | The text in `""" """` right under a def or at the top of a file. It is documentation only. |
| **random seed** | Computers fake randomness with a formula. The seed is the formula's starting number. Same seed gives the same "random" numbers every time, so experiments are repeatable. |
| **test** | A function whose name starts with `test_` that checks something. `assert x == y` fails the test if false. |
| **YAML** | A settings file format: `name: value`, indentation means nesting. |
| **module / package** | A `.py` file is a module. A folder of them (with `__init__.py`) is a package. `voicebill` is our package. |

---

## 1. `src/voicebill/seed.py` (YOUR EXERCISE)

**Purpose:** one function, `set_seed(seed)`, that makes every random generator we use start from the same number.
**Why we need it:** RL training and data sampling use randomness. If two runs can't be reproduced exactly, you can't tell
whether a change helped or you just got lucky.

There are THREE separate random generators in our world, and each must be seeded separately:
1. Python's built-in `random`
2. NumPy's `np.random`
3. PyTorch (later; not installed yet, so it must be optional)

### What the file currently has
```python
from __future__ import annotations      # lets type hints be written in newer style; ignore it, just keep it

def set_seed(seed: int) -> None:        # defines a function called set_seed that takes one integer
    """...hints..."""
    raise NotImplementedError("...")    # "crash with this message": a placeholder meaning 'not written yet'
```
Your job: delete the `raise NotImplementedError(...)` line and put real code there.

### How to do it, one step at a time
**Step 1.** Add imports at the TOP of the file, under the docstring and the `from __future__` line:
```python
import random
import numpy as np
```
**Step 2.** Inside the function (indented 4 spaces), seed the first two generators:
```python
random.seed(seed)
np.random.seed(seed)
```
Run `python -m pytest tests/test_seed.py`. Two or three tests should now pass. This is the core of the task.

**Step 3 (torch, optional).** PyTorch isn't installed, so `import torch` would crash. The pattern for "use it only if it exists":
```python
try:
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
except ImportError:
    pass
```
Read it as: "try this; if torch isn't installed (ImportError), quietly skip."
`manual_seed` seeds the CPU generator and `cuda.manual_seed_all` seeds all GPUs.

**Step 4 (bonus).** `PYTHONHASHSEED` is a setting Python reads **once, when it starts**. Setting it inside a running program is too late.
So in a comment, write that you'd set it before launching, e.g. `$env:PYTHONHASHSEED=0` in PowerShell, then run the script.

**Finished function should look like this shape:** imports on top; inside the function: random.seed, np.random.seed,
the try/except block for torch. About 8 lines total.

Commit it: `git add src/voicebill/seed.py` then `git commit -m "Implement set_seed"` then `git push`.

---

## 2. `tests/test_seed.py`

**Purpose:** automatic checks that `set_seed` works. You don't change this file.

```python
import random
import numpy as np
from voicebill.seed import set_seed       # brings in YOUR function
```
```python
def _draw():
    return random.random(), float(np.random.rand())
```
A helper (underscore = "internal use"). It takes one random number from Python and one from NumPy and returns both together as a pair.

```python
def test_same_seed_gives_same_numbers():
    set_seed(123)        # start generators at 123
    first = _draw()      # take numbers
    set_seed(123)        # reset to 123 again
    second = _draw()     # take numbers again
    assert first == second   # must be identical, otherwise the test FAILS
```
This is the definition of "reproducible".

```python
def test_different_seed_gives_different_numbers():
    set_seed(1); a = _draw()
    set_seed(2); b = _draw()
    assert a != b
```
Guards against a lazy `set_seed` that ignores its input.

```python
def test_works_without_torch_installed():
    set_seed(0)
```
No assert: the test passes if nothing crashes. This catches a missing try/except around torch.

---

## 3. `configs/default.yaml`

**Purpose:** all settings in one editable text file, so you never hunt through code to change a number.

```yaml
project:            # a group (section) called project
  name: voicebill   # key: value
  phase: 0
seed: 42            # the random seed used by set_seed
paths:
  data_dir: data    # where data goes
  runs_dir: runs    # where experiment records go
models:             # model choices. `null` = "not decided yet" (None in Python)
  asr: null         # speech-to-text model
  tts: null         # text-to-speech model
  llm_policy: null  # the decision-making language model
  embedding: null   # turns text into vectors (customer memory)
  ocr: null         # reads handwriting
  serving: null     # engine that runs the LLM fast
reward:             # the scoring rules from your brief. PLACEHOLDER numbers for now
  r_correct: 5.0    # bonus if the whole bill is exactly right
  w_wrong_drug: 10.0      # penalty: wrong medicine (worst)
  w_wrong_strength: 6.0   # penalty: wrong mg
  w_wrong_quantity: 3.0   # penalty: wrong count (mildest)
  w_split_error: 3.0      # penalty: items split wrongly
  lam_q: 0.3        # cost of ASKING a question (the key number we'll sweep later)
  lam_l: 0.05       # cost of a catalogue lookup
  lam_f: 2.0        # cost of a false trigger (chatter treated as an order)
  lam_m: 4.0        # cost of a missed order
tracking:
  backend: mlflow                       # tool that records experiments
  experiment: voicebill                 # name of the experiment folder inside it
  uri: sqlite:///runs/mlflow.db         # where it stores records (a small database file)
```
Lines starting with `#` are comments. Note: the ordering drug > strength > quantity follows your brief.

---

## 4. `src/voicebill/config.py`

**Purpose:** read `default.yaml` into Python, check it matches the expected shape, and allow command-line overrides.

```python
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from omegaconf import DictConfig, OmegaConf
```
Imports. `dataclass` and `field` build the schema. `Path` handles file paths safely on Windows. `OmegaConf` is the library that reads YAML.

```python
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"
```
`__file__` = path of this file (`.../src/voicebill/config.py`). `.resolve()` makes it absolute. `.parents[2]` goes up two folders
(`voicebill` -> `src` -> the project root). Then `/` joins path pieces. So `DEFAULT_CONFIG` always finds the yaml, wherever you run from.

```python
@dataclass
class ProjectCfg:
    name: str = "voicebill"
    phase: int = 0
```
`@dataclass` turns this into a defined shape: a "project" has a text `name` and an integer `phase`, with defaults.
The next classes (`PathsCfg`, `ModelsCfg`, `RewardCfg`, `TrackingCfg`) do the same for each yaml section.
`str | None = None` (in ModelsCfg) means "text OR nothing, default nothing", matching the `null` entries.

```python
@dataclass
class Config:
    project: ProjectCfg = field(default_factory=ProjectCfg)
    seed: int = 42
    paths: PathsCfg = field(default_factory=PathsCfg)
    ...
```
The top-level shape, made of the smaller shapes. `field(default_factory=...)` is Python's required way to say "by default, create a fresh ProjectCfg".

```python
def load_config(path=DEFAULT_CONFIG, overrides=None) -> DictConfig:
```
The one function other code calls. `overrides` is a list like `["seed=7"]`.

```python
    schema = OmegaConf.structured(Config)          # 1. the expected shape + defaults
    from_file = OmegaConf.load(path)               # 2. read the yaml
    from_cli = OmegaConf.from_dotlist(overrides or [])   # 3. turn ["seed=7"] into {seed: 7}; `or []` handles None
    return OmegaConf.merge(schema, from_file, from_cli)  # combine; LATER ones win
```
Result: yaml beats defaults, command line beats yaml. Because the schema is included, an unknown key such as `reward.lam_qq` is rejected with an error.
Usage anywhere: `cfg = load_config(); print(cfg.reward.lam_q)` gives 0.3.

---

## 5. `tests/test_config.py`

```python
def test_defaults_load():
    cfg = load_config()
    assert cfg.seed == 42
    assert cfg.models.asr is None        # models undecided in Phase 0
```
Loads defaults and checks values. `is None` is the correct way to test for "nothing".

```python
def test_override_wins_over_file():
    cfg = load_config(overrides=["seed=7", "reward.lam_q=0.9"])
    assert cfg.seed == 7
    assert cfg.reward.lam_q == 0.9
```
Proves command-line values beat the yaml. `reward.lam_q` shows dotted paths reach into sections.

```python
def test_typo_in_key_is_rejected():
    with pytest.raises(ConfigKeyError):
        load_config(overrides=["reward.lam_qq=1"])
```
`pytest.raises(X)` passes only if the code inside crashes with error X. We WANT a crash on a typo.

```python
def test_severity_ordering_is_sane():
    r = load_config().reward
    assert r.w_wrong_drug > r.w_wrong_strength > r.w_wrong_quantity
```
Protects your rule "wrong drug is worse than wrong strength, which is worse than wrong quantity" if someone edits the numbers.

---

## 6. `src/voicebill/logging_utils.py`

**Purpose:** a better `print`. It adds time, severity (INFO/WARNING/ERROR) and the source name.

```python
_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
```
The message layout: time | level (padded to 7 characters) | who logged | the text. Underscore = internal.

```python
def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)       # fetch/create a logger with this name
    if not logger.handlers:                # only set up once, else every message prints twice
        handler = logging.StreamHandler(sys.stdout)   # "send messages to the screen"
        handler.setFormatter(logging.Formatter(_FORMAT))  # use our layout
        logger.addHandler(handler)         # attach it
        logger.setLevel(level)             # ignore messages less important than this
        logger.propagate = False           # don't pass messages up to other loggers (avoids duplicates)
    return logger
```
Use: `log = get_logger("mything")` then `log.info("seed=%d", 7)`.

---

## 7. `src/voicebill/tracking.py`

**Purpose:** record every experiment run (settings used, numbers produced, code version) with MLflow, so results stay traceable.

```python
def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
```
Runs the terminal command `git rev-parse --short HEAD` from Python. It prints the short id of the latest commit (like `5b024cb`).
`capture_output/text` = "give me the printed text"; `check=True` = "crash if the command fails". `.strip()` removes the trailing newline.
If git is missing or fails, return `"unknown"` instead of crashing. Why: later you can say "this result came from commit 5b024cb".

```python
def _flatten(cfg) -> dict[str, str]:
```
MLflow wants flat `name: value` pairs, but our config is nested. This turns `{reward: {lam_q: 0.3}}` into `{"reward.lam_q": "0.3"}`.
- `OmegaConf.to_container(cfg, resolve=True)` converts the config to plain Python dicts.
- `walk(prefix, node)` is a function inside a function that calls itself (recursion): if the node is a dict, go into each key and extend the name with a dot; otherwise store the value as text.

```python
@contextmanager
def start_run(cfg, run_name=None):
```
`@contextmanager` lets you write `with start_run(cfg) as run:`. Setup happens when the block starts, cleanup when it ends, even after errors. Inside:
```python
    (REPO_ROOT / cfg.paths.runs_dir).mkdir(parents=True, exist_ok=True)   # make the runs/ folder if missing
    uri = cfg.tracking.uri
    if uri.startswith("sqlite:///") and not Path(uri.removeprefix("sqlite:///")).is_absolute():
        uri = f"sqlite:///{(REPO_ROOT / ...).as_posix()}"
```
If the database path is relative (`runs/mlflow.db`), anchor it to the project root so it lands in the same place no matter where you run from.
```python
    mlflow.set_tracking_uri(uri)                  # where to store records
    mlflow.set_experiment(cfg.tracking.experiment)  # which experiment folder
    with mlflow.start_run(run_name=run_name) as run:   # begin a run
        mlflow.log_params(_flatten(cfg))          # save ALL settings
        mlflow.set_tag("git_commit", _git_commit())   # save code version
        yield run                                 # hand control back to the caller's `with` block
```
`yield` = "pause here, let the caller's code run, then come back and clean up".

---

## 8. `scripts/smoke_run.py`

**Purpose:** a tiny program that runs config -> seed -> logging -> tracking together. If it works, the plumbing works.

```python
def main(overrides: list[str]) -> None:
    cfg = load_config(overrides=overrides)     # read settings (+ command-line changes)
    set_seed(cfg.seed)                         # fix randomness  <-- needs YOUR function
    log.info("seed=%d lam_q=%.2f", cfg.seed, cfg.reward.lam_q)   # print a line (%d = integer, %.2f = 2 decimals)

    with start_run(cfg, run_name="phase0-smoke") as run:   # open an MLflow record
        for step in range(5):                  # repeat for step = 0,1,2,3,4
            loss = 1.0 / (step + 1) + 0.01 * np.random.rand()   # fake number that shrinks like a learning curve
            mlflow.log_metric("fake_loss", float(loss), step=step)  # record it
        log.info("logged run %s", run.info.run_id)
```
```python
if __name__ == "__main__":
    main(sys.argv[1:])
```
"Only run `main` when this file is executed directly (not imported)." `sys.argv` = what you typed after the filename; `[1:]` drops the filename itself.
Run: `python scripts/smoke_run.py seed=7`.
**What to look for:** two log lines, with no red `Traceback`. Until you finish `set_seed` it ends with `NotImplementedError`. That is expected.

---

## 9. `pyproject.toml`

The project's ID card.
- `[build-system]`: how to install this folder as a package (setuptools).
- `[project]`: name, version, `requires-python = ">=3.11,<3.12"` (only Python 3.11), `dependencies` = libraries needed:
  `omegaconf` (configs), `numpy` (numbers), `mlflow` (tracking).
- `[project.optional-dependencies] dev`: extras only for development: `pytest` (tests), `ruff` (style checker).
- `[tool.setuptools.packages.find] where = ["src"]`: "the code lives in src/".
- `[tool.pytest.ini_options]`: pytest looks in `tests/`; `-q` = quiet output.
- `[tool.ruff]`: style rules, max line length 100.

Install command (done): `uv pip install -e ".[dev]"`. The `-e` (editable) means changes to your code apply instantly, with no reinstall.

---

## 10. `.gitignore`

A list of patterns git must NOT save. Key groups:
- `__pycache__/`, `*.pyc`: Python's auto-generated clutter.
- `data/*` (but `!data/README.md` keeps that one file): datasets are huge and regenerable.
- `*.safetensors`, `*.pt`, `*.bin`, `*.wav`, etc.: model weights and audio.
- `runs/`, `mlruns/`: experiment records.
- `.env`: where passwords and API keys would live. This one matters most for a public repo.

---

## 11. Daily commands (PowerShell, from the project folder)

Activate the environment (once per terminal):
```powershell
& "$HOME\.venvs\voicebill\Scripts\Activate.ps1"
```
Then:
```powershell
pytest                      # run all tests
ruff check .                # check code style
python scripts/smoke_run.py seed=7
git status                  # what changed?
git add <file>              # choose a file to save
git commit -m "message"     # save a snapshot
git push                    # upload to GitHub
```
If `python` or `pytest` says "not found", you forgot the activate line.
