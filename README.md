# vla-grounding-probe

Does a pretrained vision-language-action (VLA) model actually use the language
instruction it's given, or does it silently fall back on vision-driven shortcuts?

This project probes **SmolVLA** (Shukor et al., 2025) on **LIBERO-Goal** (Liu et al.,
2023) using both behavioral perturbation (paraphrase, object-swap, negation) and
representation-level analysis (language embeddings, cross-attention) — not just success
rate, but whether the model's internal state actually shifts when the instruction changes.

Full write-up: [`docs/research_card.md`](docs/research_card.md)

## Key Finding

Language embedding similarity was *lowest* for meaning-preserving paraphrases and
*highest* for meaning-changing object-swaps and negations — backwards from what grounded
language conditioning would predict. This held in 4/7 tasks individually, and connects to
documented "affirmation bias" / negation-blindness in CLIP-family vision-language models
(Alhamoud et al., 2025), since SmolVLA's backbone is CLIP-descended. A separate confidence
probe (action-variance under flow-matching noise resampling) found no reliable relationship
between the model's own uncertainty and actual task success — directly cross-validating a
similar finding from an earlier project on a different architecture.

See the [research card](docs/research_card.md) for full methodology, caveats, and citations.

## Setup

Requires **Linux** (WSL2 on Windows works) — LIBERO's dependency chain (`robosuite`)
declares a `sys_platform == 'linux'` marker and will not install on native Windows.

```bash
uv venv --python 3.12
uv sync
```

lerobot's `libero` extra requires an **editable install from a local clone** (a direct
git-URL editable install isn't supported by `uv`):

```bash
git clone https://github.com/huggingface/lerobot.git ../lerobot
cd ../lerobot
uv pip install --python ../vla-grounding-probe/.venv -e ".[libero,smolvla]"
cd ../vla-grounding-probe
```

On a fresh Ubuntu/WSL system you'll also need these native build dependencies (LIBERO's
simulation/rendering stack compiles some dependencies from source):
```bash
sudo apt install -y cmake build-essential libgl1 libglfw3 libglew-dev patchelf
```

Set `MUJOCO_GL=egl` for headless rendering (add to `~/.bashrc` to persist):
```bash
export MUJOCO_GL=egl
```

**Known version pin:** `numpy<=2.4,>=2.0` is required — `numba` (a transitive dependency
via robosuite/robomimic) caps numpy below 2.5, while some other dependencies want 2.0+.
This is already pinned in `pyproject.toml`; if you see a numpy version error, re-run
`uv sync` or invoke the venv's Python directly (`.venv/bin/python`) rather than `uv run`,
since `uv run` re-resolves dependencies and can occasionally fight a manual pin.

Create a `.env` file (see `.env.example`) with your AWS credentials and S3 bucket name —
required for `s3_utils.py` and anything that reads/writes episode data.

## Reproducing the Study

```bash
# Confirm the checkpoint loads and the environment is set up correctly
uv run --python .venv python scripts/test_model_load.py

# Run all 28 episodes (7 tasks x 4 instruction variants). Resumable: safe to
# re-run if interrupted, skips episodes already uploaded to S3.
# Note: ~34 min/episode on CPU -- full run is realistically an overnight job.
nohup uv run --python .venv python scripts/run_full_study.py > study_log.txt 2>&1 &

# Once complete, pull results back and compute the analysis
uv run --python .venv python analysis/build_summary.py
uv run --python .venv python analysis/per_task_breakdown.py
uv run --python .venv python analysis/calibration_check.py
uv run --python .venv python analysis/generate_plots.py
```

## Model & Checkpoint

Uses `HuggingFaceVLA/smolvla_libero` — a LIBERO-finetuned checkpoint. Note: the base
`lerobot/smolvla_base` checkpoint is **not** appropriate for this evaluation, since it's
a pretraining checkpoint requiring task-specific fine-tuning; using it zero-shot on
LIBERO produces near-random behavior that would confound the perturbation analysis.

