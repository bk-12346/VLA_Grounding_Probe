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

## Repo Structure

```
notebooks/           Colab-era exploration (superseded by local WSL pipeline, kept for history)
src/vla_grounding_probe/
  episode_runner.py  Core episode execution: runs one LIBERO episode with a custom
                      instruction, captures embedding + cross-attention + outcome
  probing.py          Embedding-shift and cross-attention-shift analysis functions
  config.py            Task list, instruction variants, seeds, checkpoint id
  s3_utils.py           S3 upload/download helpers
api/                  FastAPI results/diagnostics service (not built -- see Status below)
analysis/
  build_summary.py     Pulls all episodes from S3, computes aggregate + per-task metrics
  generate_plots.py     Produces the plots in results/plots/
  per_task_breakdown.py  Consistency check across tasks
  calibration_check.py    Phase 5 variance-vs-success analysis
scripts/
  run_full_study.py     Driver: runs all 28 (task x variant) episodes, resumable via S3
  confidence_probe.py    Phase 5 noise-resampling confidence probe
docs/research_card.md   Full write-up (Problem / What I Tested / Key Finding / Why It Matters)
results/
  summary.json           Aggregate results (small, tracked in git)
  confidence_probe.json  Phase 5 raw variance data
  plots/                 Generated figures
```

Raw per-episode data (embeddings, cross-attention summaries, videos) lives in S3, not in
this repo — `results/` holds only the small aggregated outputs.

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

## Status

- Phases 0–6 complete: environment setup, 28-episode data collection, embedding/attention
  probing, confidence calibration, plots, and write-up.
- Phase 7 (FastAPI diagnostics API + interactive dashboard) was scoped as a stretch item
  but not built, given time constraints. The `api/` directory is a placeholder for
  future work, not a working service.
- Built as a fast-follow to an earlier project (custom multimodal RL fusion policy) that
  found the same "silently ignores language" pattern on a system I built myself; this
  project tests whether it replicates on a real pretrained VLA architecture.
