from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

def main():
    print("Loading policy...")
    policy = SmolVLAPolicy.from_pretrained("HuggingFaceVLA/smolvla_libero")
    policy.eval()

    print("\n--- Top-level children only ---")
    for name, module in policy.named_children():
        n_params = sum(p.numel() for p in module.parameters())
        print(f"  {name}: {type(module).__name__} ({n_params:,} params)")

    print("\n--- One level deeper into each top-level child ---")
    for top_name, top_module in policy.named_children():
        print(f"\n  [{top_name}]")
        for name, module in top_module.named_children():
            print(f"    {name}: {type(module).__name__}")

if __name__ == "__main__":
    main()

##### OUTPUT #####
# --- Top-level children only ---
#   model: VLAFlowMatching (604,934,176 params)

# --- One level deeper into each top-level child ---

#   [model]
#     vlm_with_expert: SmolVLMWithExpertModel
#     state_proj: Linear
#     action_in_proj: Linear
#     action_out_proj: Linear
#     action_time_mlp_in: Linear
#     action_time_mlp_out: Linear

# lm_with_expert: SmolVLMWithExpertModel — this is the single module where vision and language get fused, and it's almost certainly our hook point for Phase 4's language-grounding probe. 
# The rest (state_proj, action_in_proj/out_proj, action_time_mlp_in/out) are the action-generation side.
# One architectural detail worth flagging, since it changes how we think about the probe: 
# SmolVLA is a VLAFlowMatching model — meaning actions aren't produced by a single forward pass through a decoder head, they're generated through an iterative flow-matching/denoising process conditioned on the VLM's output. 
# This is a real difference from a simpler "encoder → action logits" architecture, and it actually works in our favor for the mechanistic angle: it means "does the representation shift when language changes" has a cleaner test
# we can hook vlm_with_expert's output once per episode (the conditioning signal), independent of however many denoising steps the action head runs afterward. 
# We don't need to hook the flow-matching steps themselves for the language-grounding question.