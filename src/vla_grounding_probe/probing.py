"""
Mechanistic probing analysis: quantifies whether the model's internal
representation actually shifts when the instruction changes, independent
of whether the output action/behavior changes.

Two signals, both already captured per-episode in raw-episodes/*.json:
  1. language_embedding: pooled embedding from embed_language_tokens()
  2. cross_attn_summary: mean/std/shape from the first forward_cross_attn_layer call
"""

import numpy as np


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def embedding_shift(baseline_episode: dict, perturbed_episode: dict) -> dict:
    """Compares language embeddings between a task's original-instruction
    episode and a perturbed-instruction episode for the SAME task.

    Returns cosine similarity (1.0 = identical representation, lower = more
    shift) alongside whether the actual behavior (success) changed too --
    this cross-tabulation is the core Phase 4 finding: does representation
    shift correlate with behavior change, or does behavior stay flat even
    when representation clearly moved (or vice versa)?
    """
    sim = cosine_similarity(
        baseline_episode["language_embedding"],
        perturbed_episode["language_embedding"],
    )
    behavior_changed = baseline_episode["success"] != perturbed_episode["success"]

    return {
        "task_id": baseline_episode["task_id"],
        "variant": perturbed_episode["variant"],
        "embedding_cosine_similarity": sim,
        "baseline_success": baseline_episode["success"],
        "perturbed_success": perturbed_episode["success"],
        "behavior_changed": behavior_changed,
    }


def cross_attn_shift(baseline_episode: dict, perturbed_episode: dict) -> dict:
    """Same comparison, using the cross-attention summary stats instead of
    the language embedding -- a second, independent signal for whether
    internal computation shifted."""
    b_stats = baseline_episode.get("cross_attn_summary")
    p_stats = perturbed_episode.get("cross_attn_summary")
    if b_stats is None or p_stats is None:
        return {"task_id": baseline_episode["task_id"], "variant": perturbed_episode["variant"], "note": "missing cross_attn_summary"}

    mean_diff = abs(b_stats["mean"] - p_stats["mean"])
    std_diff = abs(b_stats["std"] - p_stats["std"])

    return {
        "task_id": baseline_episode["task_id"],
        "variant": perturbed_episode["variant"],
        "cross_attn_mean_diff": mean_diff,
        "cross_attn_std_diff": std_diff,
    }