import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
ADAPTER_DIR = os.path.join(_PROJECT_ROOT, "outputs", "prompt_enhancer_lora", "final_adapter")
MERGED_DIR = os.path.join(_PROJECT_ROOT, "outputs", "prompt_enhancer_merged")

def main():
    print("=" * 64)
    print("  PolyForge -- Merging LoRA Weights")
    print("=" * 64)

    # 1. Load the base model (Must be in 16-bit or 32-bit for merging, NOT 4-bit)
    print("\nLoading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cpu",  # We do this on CPU RAM to avoid VRAM spikes during the math
        trust_remote_code=True,
    )

    # 2. Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    # 3. Attach the adapter
    print(f"Attaching adapter from {ADAPTER_DIR}...")
    peft_model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)

    # 4. The Magic: Merge and Unload
    print("\nFusing weights together... (This might take a minute and use system RAM)")
    merged_model = peft_model.merge_and_unload()

    # 5. Save the final standalone model
    print(f"\nSaving standalone model to {MERGED_DIR}...")
    merged_model.save_pretrained(MERGED_DIR)
    tokenizer.save_pretrained(MERGED_DIR)
    
    print("Done! You now have a custom, standalone HuggingFace model.")

if __name__ == "__main__":
    main()