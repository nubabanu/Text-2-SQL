# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_NAME = "seeklhy/OmniSQL-7B"
LORA_ADAPTER_PATH = "./models/lora-adapter-seeklhy-OmniSQL-7B/checkpoint-7011"
MERGED_MODEL_PATH = "./models/finetuned-seeklhy-OmniSQL-7b-merged"


def main() -> None:
    print("Starting LoRA merge process (bf16)...")
    print(f"  Base model: {BASE_MODEL_NAME}")
    print(f"  Adapter:    {LORA_ADAPTER_PATH}")
    print(f"  Output:     {MERGED_MODEL_PATH}")

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token is None:
        raise RuntimeError("tokenizer has no pad token")

    model_with_adapter = PeftModel.from_pretrained(base_model, LORA_ADAPTER_PATH)
    merged_model = model_with_adapter.merge_and_unload()

    os.makedirs(MERGED_MODEL_PATH, exist_ok=True)
    merged_model.save_pretrained(MERGED_MODEL_PATH, max_shard_size="5GB", safe_serialization=True)
    tokenizer.save_pretrained(MERGED_MODEL_PATH)


if __name__ == "__main__":
    main()
