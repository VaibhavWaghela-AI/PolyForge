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

def main():
    print("=" * 64)
    print("  PolyForge -- Inference Testing")
    print("=" * 64)

    # 1. Load the Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    # 2. Load the Base Model (Native 16-bit to fit the GPU easily)
    print("\nLoading base Qwen model into VRAM...")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )

    # 3. Attach the Trained LoRA Adapter
    print(f"Attaching LoRA adapter from {ADAPTER_DIR}...")
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    
    print("\nModel ready! Type a basic idea to enhance (or 'quit' to exit).")
    print("-" * 64)

    # 4. Interactive Inference Loop
    while True:
        user_input = input("\nBasic Idea > ")
        if user_input.lower() in ['quit', 'exit']:
            break

        # We MUST format the prompt exactly how we trained it!
        prompt = (
            f"<|im_start|>user\n"
            f"Enhance this prompt for an isolated 3D asset generator. Focus ONLY on the object's materials, textures, and geometry. Do not include backgrounds, environments, or scenery: {user_input}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")

        # Generate the response
        outputs = model.generate(
            **inputs,
            max_new_tokens=250,      # Max length of the enhanced prompt
            temperature=0.3,         # A little bit of creativity
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
        )

        # Slice off the prompt part so we only see the new generated text
        response_ids = outputs[0][inputs.input_ids.shape[1]:]
        response = tokenizer.decode(response_ids, skip_special_tokens=True)

        print(f"\n✨ Enhanced Prompt:\n{response.strip()}")

if __name__ == "__main__":
    main()