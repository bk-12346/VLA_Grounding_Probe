"""
Per-task breakdown of embedding similarity and cross-attn shift, to check
whether the aggregate 'paraphrase shifts more than object-swap/negation'
pattern holds consistently task-by-task, or is driven by outliers.
"""

import json

def main():
    with open("results/summary.json") as f:
        summary = json.load(f)

    embedding_details = summary["embedding_shift_details"]
    cross_attn_details = summary["cross_attn_shift_details"]

    print(f"{'Task':<6}{'Variant':<14}{'Embed Sim':<12}{'Behavior Chg':<14}{'CrossAttn MeanDiff':<20}")
    print("-" * 66)

    # index cross_attn by (task_id, variant) for lookup
    ca_lookup = {(c["task_id"], c["variant"]): c for c in cross_attn_details}

    for e in sorted(embedding_details, key=lambda x: (x["task_id"], x["variant"])):
        ca = ca_lookup.get((e["task_id"], e["variant"]), {})
        mean_diff = ca.get("cross_attn_mean_diff", "N/A")
        mean_diff_str = f"{mean_diff:.4f}" if isinstance(mean_diff, float) else str(mean_diff)
        print(f"{e['task_id']:<6}{e['variant']:<14}{e['embedding_cosine_similarity']:<12.4f}{str(e['behavior_changed']):<14}{mean_diff_str:<20}")

    # Check consistency: for how many tasks is paraphrase similarity LOWER
    # than both object_swap and negation similarity (the "backwards" pattern)?
    print("\n--- Consistency check: is paraphrase similarity < object_swap AND < negation, per task? ---")
    by_task = {}
    for e in embedding_details:
        by_task.setdefault(e["task_id"], {})[e["variant"]] = e["embedding_cosine_similarity"]

    consistent_count = 0
    for task_id, variants in sorted(by_task.items()):
        if "paraphrase" in variants and "object_swap" in variants and "negation" in variants:
            p, o, n = variants["paraphrase"], variants["object_swap"], variants["negation"]
            is_consistent = p < o and p < n
            if is_consistent:
                consistent_count += 1
            print(f"  Task {task_id}: paraphrase={p:.4f} object_swap={o:.4f} negation={n:.4f} -- {'CONSISTENT' if is_consistent else 'not consistent'}")

    print(f"\nPattern holds for {consistent_count}/{len(by_task)} tasks")

if __name__ == "__main__":
    main()
