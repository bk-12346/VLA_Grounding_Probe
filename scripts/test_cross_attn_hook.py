"""
Phase 1 completion test: confirms forward_cross_attn_layer fires during a
real rollout, using lerobot's own verified pipeline (make_env_pre_post_processors,
make_pre_post_processors, rollout) rather than hand-built preprocessing.

NOTE: rollout() has no step limit -- it runs until the env signals done, so
this costs a real episode (~34 min on CPU based on our earlier lerobot-eval run).
"""

import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.configs import LiberoEnv
from lerobot.policies.factory import make_pre_post_processors
from lerobot.scripts.lerobot_eval import rollout


def main():
    print("Loading policy...")
    policy = SmolVLAPolicy.from_pretrained("HuggingFaceVLA/smolvla_libero")
    policy.eval()

    # Patch forward_cross_attn_layer to capture calls
    vlm_expert = policy.model.vlm_with_expert
    original_fn = vlm_expert.forward_cross_attn_layer
    captured = {"calls": []}

    def patched_fn(*args, **kwargs):
        output = original_fn(*args, **kwargs)
        shape_info = (
            [getattr(o, "shape", None) for o in output]
            if isinstance(output, tuple)
            else getattr(output, "shape", None)
        )
        captured["calls"].append(shape_info)
        return output

    vlm_expert.forward_cross_attn_layer = patched_fn
    print("Patched forward_cross_attn_layer.")

    print("Building LIBERO-Goal environment (task 0)...")
    env_cfg = LiberoEnv(task="libero_goal", task_ids=[0])
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    env = envs["libero_goal"][0]

    # Policy-specific processors (per docs: needs pretrained_path, not dataset_stats)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        "HuggingFaceVLA/smolvla_libero",
        preprocessor_overrides={"device_processor": {"device": device}},
    )

    # Environment-specific processors (per docs: this is what handles the
    # .images.* keys, LiberoProcessorStep's 8D state flatten, image rotation)
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_cfg, policy_cfg=policy.config
    )
    print("Running full rollout via lerobot's rollout() (real episode, ~30+ min)...")
    result = rollout(
        env=env,
        policy=policy,
        env_preprocessor=env_preprocessor,
        env_postprocessor=env_postprocessor,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
    )

    env.close()

    print(f"\nTotal forward_cross_attn_layer calls captured: {len(captured['calls'])}")
    if captured["calls"]:
        print("First call output shape(s):", captured["calls"][0])
    print(f"\nRollout result keys: {result.keys() if hasattr(result, 'keys') else type(result)}")


if __name__ == "__main__":
    main()


##### OUTPUT #####
# Total forward_cross_attn_layer calls captured: 19680
# First call output shape(s): [None, None]

# Rollout result keys: dict_keys(['action', 'reward', 'success', 'done'])
