import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def test_inference():
    print("Loading Model and Adapters for Inference...")

    base_model_id = "Qwen/Qwen2.5-1.5B"
    adapter_path = "/kaggle/working/hindi_slm_checkpoints/final_adapter"

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=torch.float16,
        device_map="auto"
    )
    
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()

    prompt_text = "एक समय की बात है, एक छोटे से गाँव में"
    inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
    
    print("\nGenerating Story...")
    gen_start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2,
            do_sample=True
        )
    gen_time = time.time() - gen_start

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print(f"\n--- Generated Story ---")
    print(generated_text)
    print(f"-----------------------")
    print(f"Generation Time: {gen_time:.2f}s")

if __name__ == "__main__":
    test_inference()
