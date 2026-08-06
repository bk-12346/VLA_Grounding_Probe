"""
Phase 5: confidence calibration via noise-resampling variance.

SmolVLA generates actions through flow matching (iterative denoising from
random noise), so there's no direct logit/entropy confidence signal like a
classifier would have. Standard proxy for stochastic generative policies:
run the SAME observation through predict_action_chunk() multiple times with
different random noise, and measure variance across the resulting action
chunks. Low variance = model converges to similar actions regardless of
starting noise (confident). High variance = unstable/uncertain.

Cheap by design: one env reset per task (no full episode rollout needed),
a handful of forward passes on that single observation.
"""

import torch
import numpy as np

from vla_grounding_probe.episode_runner import PolicyBundle
from vla_grounding_probe.config import TASK_IDS, TASK_INSTRUCTIONS
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.utils import preprocess_observation

N_SAMPLES = 5  # noise resamples per task


def get_confidence_for_task(bundle, task_id, instruction):
    env_cfg = LiberoEnv(task="libero_goal", task_ids=[task_id])
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    env = envs["libero_goal"][task_id]
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_cfg, policy_cfg=bundle.policy.config
    )

    observation, info = env.reset(seed=[42])
    observation = preprocess_observation(observation)
    observation["task"] = [instruction]
    observation = env_preprocessor(observation)
    observation = bundle.preprocessor(observation)

    action_samples = []
    with torch.inference_mode():
        for _ in range(N_SAMPLES):
            actions = bundle.policy.predict_action_chunk(observation, noise=None)
            action_samples.append(actions.cpu().numpy())

    env.close()

    # Stack samples: shape (N_SAMPLES, batch, n_steps, action_dim)
    stacked = np.stack(action_samples, axis=0)
    # Variance across the noise-sample dimension, averaged over everything else
    variance = float(np.var(stacked, axis=0).mean())
    return variance


def main():
    bundle = PolicyBundle()
    results = []

    for task_id in TASK_IDS:
        instruction = TASK_INSTRUCTIONS[task_id]["original"]
        print(f"Task {task_id}: probing confidence ({N_SAMPLES} noise samples)...")
        variance = get_confidence_for_task(bundle, task_id, instruction)
        print(f"  action variance: {variance:.6f}")
        results.append({"task_id": task_id, "action_variance": variance})

    print("\n--- Summary ---")
    for r in results:
        print(f"Task {r['task_id']}: variance={r['action_variance']:.6f}")

    import json
    with open("results/confidence_probe.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nWritten to results/confidence_probe.json")


if __name__ == "__main__":
    main()
