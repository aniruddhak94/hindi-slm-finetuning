import time
import json
import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

def train_model():
    start_time = time.time()
    print("Starting Model Training Setup...")

    model_id = "Qwen/Qwen2.5-1.5B" 
    data_path = "/kaggle/working/processed_hindi_data"
    output_dir = "/kaggle/working/hindi_slm_checkpoints"
    metrics_file = "/kaggle/working/training_metrics.json"

    dataset = load_from_disk(data_path)

    print("Loading Base Model in fp16 across 2 GPUs...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16, 
        device_map="auto" 
    )
    model.gradient_checkpointing_enable()

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    training_args = SFTConfig(
        output_dir=output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        optim="adamw_torch",
        save_steps=100,
        logging_steps=10,
        learning_rate=2e-4,
        max_grad_norm=1.0,
        num_train_epochs=1,
        warmup_steps=100,
        lr_scheduler_type="cosine",
        fp16=True,
        report_to="none",
        dataset_text_field="text",
        max_seq_length=512,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        peft_config=peft_config,
    )

    print("Starting Training...")
    train_result = trainer.train()

    # Save final adapter
    final_adapter_path = f"{output_dir}/final_adapter"
    trainer.model.save_pretrained(final_adapter_path)

    # Save metrics
    metrics = {
        "train_loss": train_result.training_loss,
        "train_runtime_seconds": train_result.metrics.get("train_runtime", 0),
        "total_setup_and_train_time_seconds": time.time() - start_time,
    }
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Training Complete! Loss: {train_result.training_loss:.4f}")
    print(f"Adapter saved to: {final_adapter_path}")

if __name__ == "__main__":
    train_model()
