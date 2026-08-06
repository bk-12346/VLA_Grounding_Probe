"""
Phase 6: generates the core plots for the research card.
  1. Success rate by perturbation type
  2. Embedding similarity by perturbation type (per-task, shows the pattern
     isn't just an aggregate artifact)
  3. Action-variance vs. success (Phase 5 calibration check)
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt

Path("results/plots").mkdir(parents=True, exist_ok=True)

with open("results/summary.json") as f:
    summary = json.load(f)
with open("results/confidence_probe.json") as f:
    variance_data = {r["task_id"]: r["action_variance"] for r in json.load(f)}


# --- Plot 1: Success rate by variant ---
variants = list(summary["success_rate_by_variant"].keys())
rates = [summary["success_rate_by_variant"][v] * 100 for v in variants]

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(variants, rates, color=["#4C72B0", "#55A868", "#C44E52", "#8172B2"])
ax.set_ylabel("Success rate (%)")
ax.set_title("Success Rate by Instruction Variant (LIBERO-Goal, 7 tasks, N=1/variant)")
ax.set_ylim(0, 100)
for bar, rate in zip(bars, rates):
    ax.text(bar.get_x() + bar.get_width()/2, rate + 2, f"{rate:.0f}%", ha="center")
plt.tight_layout()
plt.savefig("results/plots/success_rate_by_variant.png", dpi=150)
plt.close()


# --- Plot 2: Embedding similarity by variant, per-task ---
embedding_details = summary["embedding_shift_details"]
by_task = {}
for e in embedding_details:
    by_task.setdefault(e["task_id"], {})[e["variant"]] = e["embedding_cosine_similarity"]

task_ids = sorted(by_task.keys())
variant_order = ["paraphrase", "object_swap", "negation"]
colors = {"paraphrase": "#55A868", "object_swap": "#C44E52", "negation": "#8172B2"}

fig, ax = plt.subplots(figsize=(9, 5))
width = 0.25
x = range(len(task_ids))
for i, variant in enumerate(variant_order):
    values = [by_task[t][variant] for t in task_ids]
    offset = (i - 1) * width
    ax.bar([xi + offset for xi in x], values, width, label=variant, color=colors[variant])

ax.set_xticks(list(x))
ax.set_xticklabels([f"Task {t}" for t in task_ids])
ax.set_ylabel("Cosine similarity to original instruction embedding")
ax.set_title("Language Embedding Similarity by Perturbation Type, Per Task")
ax.set_ylim(0, 1.0)
ax.legend()
ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=0.5)
plt.tight_layout()
plt.savefig("results/plots/embedding_similarity_per_task.png", dpi=150)
plt.close()


# --- Plot 3: Action-variance vs. success (Phase 5) ---
original_episodes = [b for b in summary["behavioral"] if b["variant"] == "original"]
xs = [variance_data[e["task_id"]] for e in original_episodes]
ys = [1 if e["success"] else 0 for e in original_episodes]
labels = [e["task_id"] for e in original_episodes]

fig, ax = plt.subplots(figsize=(7, 5))
colors_pts = ["#55A868" if y == 1 else "#C44E52" for y in ys]
ax.scatter(xs, ys, c=colors_pts, s=100, zorder=3)
for x, y, label in zip(xs, ys, labels):
    ax.annotate(f"T{label}", (x, y), textcoords="offset points", xytext=(5, 5))
ax.set_xlabel("Action variance (noise-resampling, N=5 samples)")
ax.set_ylabel("Success (1) / Failure (0)")
ax.set_yticks([0, 1])
ax.set_title("Action Variance vs. Task Success (Original Instructions, N=7)")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/plots/variance_vs_success.png", dpi=150)
plt.close()

print("Plots saved to results/plots/:")
print("  - success_rate_by_variant.png")
print("  - embedding_similarity_per_task.png")
print("  - variance_vs_success.png")
