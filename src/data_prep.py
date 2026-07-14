import os
import time
from datasets import load_dataset
from transformers import AutoTokenizer

def prepare_data():
    start_time = time.time()
    print("Starting Data Preparation...")

    dataset_name = "OmAlve/TinyStories-Hindi"
    model_id = "Qwen/Qwen2.5-1.5B"
    output_dir = "/kaggle/working/processed_hindi_data"

    print(f"Loading dataset: {dataset_name}")
    dataset = load_dataset(dataset_name, split="train")
    
    # Subsample for Kaggle limits
    dataset = dataset.select(range(20000)) 
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # Dynamically find the text column
    text_column = list(dataset.features.keys())[0]

    def format_text(example):
        # Format for causal language modeling
        text = example[text_column]
        return {"text": f"<story>{text}</story>"}

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            max_length=512,
            truncation=True,
            padding="max_length"
        )

    print("Formatting and tokenizing data...")
    dataset = dataset.map(format_text, remove_columns=dataset.column_names)
    dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    dataset.set_format("torch")

    os.makedirs(output_dir, exist_ok=True)
    dataset.save_to_disk(output_dir)

    print(f"Data Preparation Complete in {time.time() - start_time:.2f}s.")
    print(f"Saved {len(dataset)} samples to {output_dir}")

if __name__ == "__main__":
    prepare_data()
