"""
Pulls all 28 episodes from S3 and computes:
  - Behavioral summary: success rate by task x variant
  - Embedding-shift analysis: cosine similarity between each perturbed
    variant and its task's original instruction (Phase 4 primary metric)
  - Cross-attention shift: same comparison using cross_attn_summary (Phase 4 secondary)
  - Confidence/calibration placeholder note (Phase 5 -- see note below)

Writes results/summary.json (small, tracked in git) with everything needed
for Phase 6 plots and the research card.
"""

import json
from pathlib import Path

from vla_grounding_probe.config import TASK_IDS, PERTURBATION_TYPES
from vla_grounding_probe.s3_utils import download_json
from vla_grounding_probe.probing import embedding_shift, cross_attn_shift


def load_all_episodes() -> dict:
    """Returns {task_id: {variant: episode_dict}}"""
    episodes = {}
    for task_id in TASK_IDS:
        episodes[task_id] = {}
        for variant in PERTURBATION_TYPES:
            key = f"raw-episodes/task{task_id}_{variant}.json"
            episodes[task_id][variant] = download_json(key)
    return episodes


def main():
    print("Downloading all 28 episodes from S3...")
    episodes = load_all_episodes()

    # --- Behavioral summary ---
    behavioral = []
    for task_id in TASK_IDS:
        for variant in PERTURBATION_TYPES:
            ep = episodes[task_id][variant]
            behavioral.append({
                "task_id": task_id,
                "variant": variant,
                "success": ep["success"],
                "total_reward": ep["total_reward"],
                "steps": ep["steps"],
            })

    # --- Embedding + cross-attn shift (perturbed vs. that task's original) ---
    embedding_results = []
    cross_attn_results = []
    for task_id in TASK_IDS:
        baseline = episodes[task_id]["original"]
        for variant in ["paraphrase", "object_swap", "negation"]:
            perturbed = episodes[task_id][variant]
            embedding_results.append(embedding_shift(baseline, perturbed))
            cross_attn_results.append(cross_attn_shift(baseline, perturbed))

    # --- Aggregate patterns ---
    overall_success_rate = sum(b["success"] for b in behavioral) / len(behavioral)
    success_by_variant = {}
    for variant in PERTURBATION_TYPES:
        entries = [b for b in behavioral if b["variant"] == variant]
        success_by_variant[variant] = sum(e["success"] for e in entries) / len(entries)

    avg_embedding_sim_by_variant = {}
    for variant in ["paraphrase", "object_swap", "negation"]:
        sims = [e["embedding_cosine_similarity"] for e in embedding_results if e["variant"] == variant]
        avg_embedding_sim_by_variant[variant] = sum(sims) / len(sims)

    # Core diagnostic cross-tab: cases where representation barely shifted
    # (high cosine sim) despite instruction meaningfully changing -- this is
    # the "silently ignores language" signal, mirroring the multimodal RL finding.
    behavior_unchanged_despite_perturbation = [
        e for e in embedding_results if not e["behavior_changed"]
    ]

    summary = {
        "n_episodes": len(behavioral),
        "overall_success_rate": overall_success_rate,
        "success_rate_by_variant": success_by_variant,
        "avg_embedding_similarity_by_variant": avg_embedding_sim_by_variant,
        "behavioral": behavioral,
        "embedding_shift_details": embedding_results,
        "cross_attn_shift_details": cross_attn_results,
        "n_cases_behavior_unchanged": len(behavior_unchanged_despite_perturbation),
        "n_perturbed_comparisons": len(embedding_results),
    }

    Path("results").mkdir(exist_ok=True)
    with open("results/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nOverall success rate: {overall_success_rate:.1%}")
    print(f"Success rate by variant: {success_by_variant}")
    print(f"Avg embedding similarity by variant: {avg_embedding_sim_by_variant}")
    print(f"Behavior unchanged in {len(behavior_unchanged_despite_perturbation)}/{len(embedding_results)} perturbed comparisons")
    print("\nWritten to results/summary.json")


if __name__ == "__main__":
    main()
