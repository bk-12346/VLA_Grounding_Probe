"""
Full 28-episode study driver: 7 tasks x 4 instruction variants x 1 trial.

Resumable: checks S3 before running each episode, skips ones already done.
This matters because the full run is ~10-16 hours -- if WSL restarts, your
laptop sleeps, or anything interrupts it, re-running this script picks up
exactly where it left off instead of re-doing completed (expensive) episodes.
"""

import json
import time
import traceback

from vla_grounding_probe.config import TASK_IDS, TASK_INSTRUCTIONS, PERTURBATION_TYPES, BASE_SEED
from vla_grounding_probe.episode_runner import PolicyBundle, run_episode
from vla_grounding_probe.s3_utils import upload_json, key_exists


def episode_key(task_id: int, variant: str) -> str:
    return f"raw-episodes/task{task_id}_{variant}.json"


def main():
    bundle = PolicyBundle()

    total = len(TASK_IDS) * len(PERTURBATION_TYPES)
    done_count = 0
    episode_index = 0

    print(f"Starting full study: {len(TASK_IDS)} tasks x {len(PERTURBATION_TYPES)} variants = {total} episodes\n")

    for task_id in TASK_IDS:
        for variant in PERTURBATION_TYPES:
            episode_index += 1
            key = episode_key(task_id, variant)

            # Resume support: skip if already uploaded to S3
            if key_exists(key):
                print(f"[{episode_index}/{total}] task={task_id} variant={variant} -- ALREADY DONE, skipping")
                done_count += 1
                continue

            instruction = TASK_INSTRUCTIONS[task_id][variant]
            seed = BASE_SEED + episode_index  # unique, reproducible seed per episode

            print(f"[{episode_index}/{total}] task={task_id} variant={variant} seed={seed}")
            print(f"    instruction: \"{instruction}\"")

            start = time.time()
            try:
                result = run_episode(bundle, task_id=task_id, variant=variant,
                                      instruction=instruction, seed=seed, max_steps=200)
                upload_json(result, key)
                elapsed = time.time() - start
                done_count += 1
                print(f"    DONE in {elapsed/60:.1f} min -- success={result['success']}\n")

            except Exception as e:
                # Log the failure but keep going -- one bad episode shouldn't
                # kill a 10+ hour run. We can investigate/re-run failed ones
                # individually afterward (this episode simply won't have an
                # S3 key, so the resume logic will retry it next run).
                print(f"    FAILED: {type(e).__name__}: {e}")
                traceback.print_exc()
                print()

    print(f"\nStudy complete: {done_count}/{total} episodes done.")


if __name__ == "__main__":
    main()