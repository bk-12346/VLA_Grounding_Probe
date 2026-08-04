from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

def main():
    print("Loading policy...")
    policy = SmolVLAPolicy.from_pretrained("HuggingFaceVLA/smolvla_libero")
    policy.eval()

    vlm = policy.model.vlm_with_expert
    print(f"\n--- Children of vlm_with_expert ({type(vlm).__name__}) ---")
    for name, module in vlm.named_children():
        n_params = sum(p.numel() for p in module.parameters())
        print(f"  {name}: {type(module).__name__} ({n_params:,} params)")

    # Also check what methods/attributes it exposes — flow-matching VLA models
    # sometimes have an explicit method like `forward` or `get_vlm_features`
    # that's more useful to hook than a raw submodule
    print("\n--- Public methods on vlm_with_expert ---")
    for attr in dir(vlm):
        if not attr.startswith("_") and callable(getattr(vlm, attr, None)):
            print(f"  {attr}")

if __name__ == "__main__":
    main()


##### OUTPUT #####
# --- Children of vlm_with_expert (SmolVLMWithExpertModel) ---
#   vlm: SmolVLMForConditionalGeneration (507,482,304 params)
#   lm_expert: LlamaModel (96,696,800 params)

# --- Public methods on vlm_with_expert ---
#   add_module
#   apply
#   bfloat16
#   buffers
#   children
#   compile
#   cpu
#   cuda
#   double
#   eager_attention_forward
#   embed_image
#   embed_language_tokens
#   eval
#   extra_repr
#   float
#   forward
#   forward_attn_layer
#   forward_cross_attn_layer
#   get_attention_interface
#   get_buffer
#   get_extra_state
#   get_model_layers
#   get_parameter
#   get_submodule
#   get_vlm_model
#   half
#   ipu
#   lm_expert
#   load_state_dict
#   modules
#   mtia
#   named_buffers
#   named_children
#   named_modules
#   named_parameters
#   parameters
#   processor
#   register_backward_hook
#   register_buffer
#   register_forward_hook
#   register_forward_pre_hook
#   register_full_backward_hook
#   register_full_backward_pre_hook
#   register_load_state_dict_post_hook
#   register_load_state_dict_pre_hook
#   register_module
#   register_parameter
#   register_state_dict_post_hook
#   register_state_dict_pre_hook
#   requires_grad_
#   set_extra_state
#   set_requires_grad
#   set_submodule
#   share_memory
#   smart_apply
#   state_dict
#   to
#   to_empty
#   train
#   type
#   vlm
#   xpu
#   zero_grad

# 1. embed_language_tokens — almost certainly gives us clean, isolated language embeddings straight from the instruction text. 
# This is the most direct thing to compare original vs. perturbed instructions on 
# if this embedding barely shifts when the instruction meaningfully changes, that's already suggestive.

# 2. forward_cross_attn_layer — this is the actual fusion mechanism, where the lm_expert (the action-side Llama model) attends over the VLM's vision/language features. 
# This is the real "does language actually influence the action pathway" checkpoint 
# hooking this gives us attention weights we can directly inspect per instruction variant, which is a much more precise mechanistic signal than a generic hidden-state diff.