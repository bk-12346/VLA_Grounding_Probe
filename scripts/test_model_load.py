def main():
    print("Attempting to load LIBERO-finetuned SmolVLA checkpoint...")
    try:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    except ImportError as e:
        print(f"IMPORT FAILED: {e}")
        return

    try:
        policy = SmolVLAPolicy.from_pretrained("HuggingFaceVLA/smolvla_libero")
        policy.eval()
        print("SUCCESS: model loaded.")
    except Exception as e:
        print(f"LOAD FAILED: {type(e).__name__}: {e}")

if __name__ == "__main__":
    main()