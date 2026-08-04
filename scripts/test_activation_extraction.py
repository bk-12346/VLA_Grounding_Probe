import torch
import numpy as np
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

def main():
    print("Loading policy...")
    policy = SmolVLAPolicy.from_pretrained("HuggingFaceVLA/smolvla_libero")
    policy.eval()

    print("\n--- Inspecting model structure ---")
    print(type(policy))
    print("\nTop-level submodules:")
    for name, module in policy.named_children():
        print(f"  {name}: {type(module).__name__}")

    # Try to find the underlying VLM/transformer backbone, since that's
    # where language-conditioned hidden states / attention would live
    print("\n--- Looking for a VLM or transformer backbone ---")
    for name, module in policy.named_modules():
        if any(k in name.lower() for k in ["vlm", "backbone", "transformer", "language"]):
            print(f"  {name}: {type(module).__name__}")

    # Attempt a forward hook on a plausible internal module to capture
    # activations during a dummy call. We don't have a real observation
    # here yet, so this just confirms whether hooking is structurally possible.
    print("\n--- Testing forward hook registration ---")
    captured = {}

    def make_hook(name):
        def hook(module, input, output):
            captured[name] = output
        return hook

    hook_handles = []
    for name, module in policy.named_modules():
        if any(k in name.lower() for k in ["vlm", "backbone"]):
            handle = module.register_forward_hook(make_hook(name))
            hook_handles.append(handle)
            print(f"  Hook registered on: {name}")

    print(f"\nTotal hooks registered: {len(hook_handles)}")
    print("(Real forward pass with actual observation needed to confirm hooks fire — next step.)")

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()