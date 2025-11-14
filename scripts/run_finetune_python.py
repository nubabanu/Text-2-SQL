import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
import os

BASE_MODEL_NAME = "seeklhy/OmniSQL-7B" 
TRAIN_DATA_PATH = "./train_data/finetune_data.jsonl"
OUTPUT_DIR = "./models/lora-adapter-seeklhy-OmniSQL-7B"

def main():

    dataset = load_dataset("json", data_files=TRAIN_DATA_PATH, split="train")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print(f" Loading base model: {BASE_MODEL_NAME}")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto", 
        trust_remote_code=True,
        low_cpu_mem_usage=True,  
        max_memory={0: "22GB"})  
    
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    print(" Base model and tokenizer loaded.")

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_config = LoraConfig(
        r=8,                      
        lora_alpha=16,            
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear"  
    )
    model = get_peft_model(model, lora_config)
    print(" LoRA configured.")

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,        
        gradient_checkpointing=True,          
        learning_rate=2e-4,
        num_train_epochs=3,
        logging_steps=10,
        save_strategy="epoch",
        fp16=True,                            
        optim="paged_adamw_8bit",            
        max_grad_norm=0.3,                    
        warmup_ratio=0.03,                    
        push_to_hub=False
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=lora_config,
        args=training_args,
    )
    
    trainer.train()

if __name__ == "__main__":
    main()

