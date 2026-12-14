"""
train.py - Fine-tune Qwen2.5-1.5B-Instruct with QLoRA for prompt enhancement.

Loads the Hunyuan training dataset (instruction / output pairs), applies
4-bit quantisation via BitsAndBytes, attaches a LoRA adapter, and trains
with SFTTrainer from TRL.

Usage:
    python -m core.train
    # or
    python core/train.py
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Shuts up TF warnings

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
DATASET_PATH = os.path.join(_PROJECT_ROOT, "data", "hunyuan_training_data.jsonl")
OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "outputs", "prompt_enhancer_lora")
ADAPTER_DIR = os.path.join(OUTPUT_DIR, "final_adapter")


# ---------------------------------------------------------------------------
# Formatting function  (Qwen ChatML template)
# ---------------------------------------------------------------------------
def format_prompt(example: dict) -> str:
    """Convert an instruction/output pair into the Qwen ChatML format."""
    return (
        f"<|im_start|>user\n"
        f"Enhance this prompt for a 3D generator: {example['instruction']}"
        f"<|im_end|>\n"
        f"<|im_start|>assistant\n"
        f"{example['output']}"
        f"<|im_end|>"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 64)
    print("  PolyForge -- QLoRA Fine-Tuning")
    print(f"  Model   : {MODEL_ID}")
    print(f"  Dataset : {DATASET_PATH}")
    print(f"  Output  : {OUTPUT_DIR}")
    print("=" * 64)

    # ── Dataset ───────────────────────────────────────────────────────
    dataset = load_dataset("json", data_files=DATASET_PATH, split="train")
    print(f"\nDataset loaded: {len(dataset)} rows")

    # ── Tokenizer ────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    # ── 4-Bit Quantization Config ────────────────────────────────────
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # ── Model ────────────────────────────────────────────────────────
    print("\nLoading model in 4-bit...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        # quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    print("Model loaded successfully!")

    # ── LoRA config ──────────────────────────────────────────────────
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
    )

    # ── Training / SFT config ────────────────────────────────────────
    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        optim="adamw_torch",         
        save_steps=50,
        logging_steps=10,
        learning_rate=2e-4,
        max_grad_norm=0.3,
        max_steps=200,
        warmup_ratio=0.03,
        lr_scheduler_type="constant",
        bf16=True,  # Fixed typo from bfp16
    )

    # ── Trainer ──────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=lora_config,
        formatting_func=format_prompt,
        args=sft_config,
        processing_class=tokenizer
    )

    # ── Train ────────────────────────────────────────────────────────
    print("\nStarting training ...\n")
    trainer.train()

    # ── Save adapter ─────────────────────────────────────────────────
    print(f"\nSaving adapter to {ADAPTER_DIR} ...")
    trainer.model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)
    print("Done!")

if __name__ == "__main__":
    main()
