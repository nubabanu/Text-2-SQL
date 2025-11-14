# merge_lora_fp16.py
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

# --- Configuration ---
BASE_MODEL_NAME = "seeklhy/OmniSQL-7B"
LORA_ADAPTER_PATH = "./models/lora-adapter-seeklhy-OmniSQL-7B/checkpoint-7011"
MERGED_MODEL_PATH = "./models/finetuned-seeklhy-OmniSQL-7b-merged"

def main():
   
    print(" Starting LoRA Merge Process (Full Precision)...")
    print(f"   - Base Model: {BASE_MODEL_NAME}")
    print(f"   - Adapter: {LORA_ADAPTER_PATH}")
    print(f"   - Output: {MERGED_MODEL_PATH}")

    print("\n Loading base model in full precision (bf16)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        torch_dtype=torch.bfloat16, 
        device_map="auto",
        trust_remote_code=True,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    print(" Base model and tokenizer loaded in full precision.")

    print("\n Loading LoRA adapter...")
    model_with_adapter = PeftModel.from_pretrained(base_model, LORA_ADAPTER_PATH)
    print(" LoRA adapter loaded.")

    print("\n Merging LoRA weights into base model...")
    merged_model = model_with_adapter.merge_and_unload()
    print(" LoRA adapter merged successfully.")

    print(f"\n Saving merged model to: {MERGED_MODEL_PATH}")
    os.makedirs(MERGED_MODEL_PATH, exist_ok=True)
    
    merged_model.save_pretrained(
        MERGED_MODEL_PATH,
        max_shard_size="5GB",
        safe_serialization=True
    )
    tokenizer.save_pretrained(MERGED_MODEL_PATH)


if __name__ == "__main__":
    main()
