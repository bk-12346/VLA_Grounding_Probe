import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

def main():
    print("Loading policy...")
    policy = SmolVLAPolicy.from_pretrained("HuggingFaceVLA/smolvla_libero")
    policy.eval()

    vlm = policy.model.vlm_with_expert

    print(f"\nProcessor type: {type(vlm.processor)}")
    print(f"Processor attributes: {[a for a in dir(vlm.processor) if not a.startswith('_')]}")

    tokenizer = getattr(vlm.processor, "tokenizer", vlm.processor)

    original = "put the bowl on the plate"
    paraphrase = "place the bowl onto the plate"
    swapped = "put the cup on the plate"
    negated = "do not put the bowl on the plate"

    with torch.no_grad():
        for label, instruction in [("original", original), ("paraphrase", paraphrase),
                                     ("object_swap", swapped), ("negation", negated)]:
            try:
                tokens = tokenizer(instruction, return_tensors="pt")
                input_ids = tokens["input_ids"]
                print(f"\n{label}: tokenized shape={input_ids.shape}")
                emb = vlm.embed_language_tokens(input_ids)
                print(f"{label}: embedding shape={emb.shape if hasattr(emb, 'shape') else type(emb)}")
            except Exception as e:
                print(f"{label}: FAILED - {type(e).__name__}: {e}")

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()


##### OUTPUT #####
# original: tokenized shape=torch.Size([1, 6])
# original: embedding shape=torch.Size([1, 6, 960])

# paraphrase: tokenized shape=torch.Size([1, 6])
# paraphrase: embedding shape=torch.Size([1, 6, 960])

# object_swap: tokenized shape=torch.Size([1, 6])
# object_swap: embedding shape=torch.Size([1, 6, 960])

# negation: tokenized shape=torch.Size([1, 8])
# negation: embedding shape=torch.Size([1, 8, 960])

