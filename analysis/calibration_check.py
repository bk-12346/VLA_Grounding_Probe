"""
Phase 5: does action-variance (our confidence proxy) actually predict
success/failure on the original-instruction episodes? This directly
cross-validates the RL project's confidence-miscalibration finding on
a new architecture.
"""

import json

def main():
    with open("results/confidence_probe.json") as f:
        variance_data = {r["task_id"]: r["action_variance"] for r in json.load(f)}

    with open("results/summary.json") as f:
        summary = json.load(f)

    original_episodes = [b for b in summary["behavioral"] if b["variant"] == "original"]

    print(f"{'Task':<6}{'Variance':<12}{'Success':<10}")
    print("-" * 28)
    for ep in sorted(original_episodes, key=lambda x: x["task_id"]):
        var = variance_data.get(ep["task_id"], "N/A")
        var_str = f"{var:.6f}" if isinstance(var, float) else str(var)
        print(f"{ep['task_id']:<6}{var_str:<12}{str(ep['success']):<10}")

    succeeded = [variance_data[e["task_id"]] for e in original_episodes if e["success"]]
    failed = [variance_data[e["task_id"]] for e in original_episodes if not e["success"]]

    print(f"\nMean variance | succeeded tasks: {sum(succeeded)/len(succeeded):.6f}" if succeeded else "\nNo successes")
    print(f"Mean variance | failed tasks: {sum(failed)/len(failed):.6f}" if failed else "No failures")

if __name__ == "__main__":
    main()


# ***** OUTPUT *****

# Task  Variance    Success   
# ----------------------------
# 0     0.117783    False     
# 1     0.081450    True      
# 2     0.142493    True      
# 3     0.051603    False     
# 4     0.102258    False     
# 5     0.062877    False     
# 6     0.087856    True      

# Mean variance | succeeded tasks: 0.103933
# Mean variance | failed tasks: 0.083630
