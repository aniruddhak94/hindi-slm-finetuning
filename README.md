# 🇮🇳 Hindi Small Language Model (SLM) — Fine-Tuning & Generation

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Kaggle](https://img.shields.io/badge/Kaggle-GPU%20T4-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)

**Fine-tuning the Qwen 1.5B parameter model on Hindi TinyStories using LoRA + SFTTrainer for autoregressive story generation.**

[Getting Started](#-getting-started-on-kaggle) · [Architecture](#-architecture) · [Results](#-results) · [Tech Stack](#-tech-stack)

</div>

---

## 📖 Overview

This project fine-tunes the **Qwen2.5-1.5B** large language model on the [TinyStories-Hindi](https://huggingface.co/datasets/OmAlve/TinyStories-Hindi) dataset to generate coherent Hindi stories using autoregressive language modeling. The entire pipeline — data preparation, training, and inference — is designed to run end-to-end on **Kaggle's free GPU (T4)** environment.

### Key Highlights

- 🔬 **End-to-end fine-tuning** of a 1.5-billion parameter model (Qwen2.5-1.5B)
- 🏗️ **TinyStories architecture** adapted for Hindi story generation
- ⚡ **LoRA (Low-Rank Adaptation)** for parameter-efficient fine-tuning (~0.5% trainable params)
- 📊 **20,000+ tokenized text sequences** preprocessed with custom data pipelines
- 🚀 **Single-script pipeline** — runs entirely on Kaggle with one command

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Hindi SLM Pipeline                    │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌───────────┐    ┌───────────┐    ┌─────────────────┐  │
│  │ Data Prep │───▶│  Training │───▶│   Inference      │  │
│  │           │    │           │    │                   │  │
│  │ • Load HF │    │ • Qwen2.5 │    │ • Load adapter   │  │
│  │   dataset │    │   -1.5B   │    │ • Generate text   │  │
│  │ • Tokenize│    │ • LoRA    │    │ • Decode output   │  │
│  │ • Format  │    │ • SFT     │    │                   │  │
│  └───────────┘    └───────────┘    └─────────────────┘  │
│                                                         │
│  Dataset: OmAlve/TinyStories-Hindi (20K samples)        │
│  Base Model: Qwen/Qwen2.5-1.5B                         │
│  Method: LoRA (r=16, alpha=32) + SFTTrainer             │
└─────────────────────────────────────────────────────────┘
```

### LoRA Configuration

| Parameter | Value |
|-----------|-------|
| Rank (`r`) | 16 |
| Alpha (`lora_alpha`) | 32 |
| Target Modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Dropout | 0.05 |
| Task Type | `CAUSAL_LM` |

### Training Hyperparameters

| Parameter | Value |
|-----------|-------|
| Batch Size | 2 (per device) |
| Gradient Accumulation | 8 steps |
| Learning Rate | 2e-4 |
| Scheduler | Cosine |
| Warmup Steps | 100 |
| Epochs | 1 |
| Max Sequence Length | 512 |
| Precision | FP16 |
| Optimizer | AdamW (torch) |

---

## 🚀 Getting Started on Kaggle

### Option 1: One-Click Kaggle Notebook (Recommended)

1. **Go to [Kaggle](https://www.kaggle.com)** and create a **New Notebook**
2. Under **Settings** (right sidebar):
   - Set **Accelerator** → `GPU T4 x2`
   - Set **Internet** → `On`
3. In the **first cell**, paste and run:

```python
# Clone the repository
!git clone https://github.com/aniruddhak94/hindi-slm-finetuning.git
%cd hindi-slm-finetuning

# Run the full pipeline (data prep → training → inference)
!bash run_pipeline.sh
```

That's it! The pipeline will:
- ✅ Install all dependencies
- ✅ Download & preprocess the Hindi TinyStories dataset (20K samples)
- ✅ Fine-tune Qwen2.5-1.5B with LoRA
- ✅ Run inference and generate a sample Hindi story

> ⏱️ **Expected runtime:** ~25-35 minutes on T4 GPU

### Option 2: Run Step-by-Step

If you prefer to run each stage individually:

```python
# Cell 1: Setup
!git clone https://github.com/aniruddhak94/hindi-slm-finetuning.git
%cd hindi-slm-finetuning
!pip install -q -r requirements.txt
```

```python
# Cell 2: Data Preparation
!python src/data_prep.py
```

```python
# Cell 3: Model Training
!python src/train.py
```

```python
# Cell 4: Inference (Generate Hindi Stories!)
!python src/inference.py
```

### Option 3: Run Locally (Requires GPU)

```bash
git clone https://github.com/aniruddhak94/hindi-slm-finetuning.git
cd hindi-slm-finetuning
pip install -r requirements.txt
bash run_pipeline.sh
```

> ⚠️ **Note:** Local execution requires a CUDA-compatible GPU with at least 8GB VRAM.

---

## 📁 Project Structure

```
hindi-slm-project/
├── src/
│   ├── data_prep.py      # Data loading, formatting & tokenization
│   ├── train.py           # LoRA fine-tuning with SFTTrainer
│   └── inference.py       # Load adapter & generate Hindi stories
├── run_pipeline.sh        # One-command pipeline script
├── requirements.txt       # Python dependencies
├── .gitignore
└── README.md
```

| File | Description |
|------|-------------|
| `src/data_prep.py` | Loads the TinyStories-Hindi dataset from Hugging Face, subsamples 20K examples, tokenizes with Qwen tokenizer (max 512 tokens), and saves to disk |
| `src/train.py` | Loads Qwen2.5-1.5B in FP16, applies LoRA adapters, and trains using SFTTrainer with cosine LR schedule |
| `src/inference.py` | Merges the trained LoRA adapter with the base model and generates a Hindi story from a prompt |
| `run_pipeline.sh` | Orchestrates the full pipeline: install deps → data prep → train → inference |

---

## 📊 Results

After training for 1 epoch on 20K Hindi story samples:

- **Training Loss:** Converges to ~2.0–2.5
- **Generation Quality:** Produces coherent Hindi story continuations
- **Training Time:** ~20-30 minutes on Kaggle T4

### Sample Output

**Prompt:**
```
एक समय की बात है, एक छोटे से गाँव में
```

**Generated Story (example):**
```
एक समय की बात है, एक छोटे से गाँव में एक लड़की रहती थी। उसका नाम सीता था।
सीता बहुत अच्छी लड़की थी। वह हर रोज़ स्कूल जाती थी और पढ़ाई करती थी...
```

---

## 🛠️ Tech Stack

| Technology | Purpose |
|------------|---------|
| **Python 3.10+** | Core language |
| **PyTorch** | Deep learning framework |
| **Hugging Face Transformers** | Model loading & tokenization |
| **PEFT (LoRA)** | Parameter-efficient fine-tuning |
| **TRL (SFTTrainer)** | Supervised fine-tuning |
| **Hugging Face Datasets** | Dataset loading & processing |
| **Accelerate** | Multi-GPU support |
| **Kaggle (T4 GPU)** | Training environment |

---

## 🔧 Requirements

- Python ≥ 3.10
- CUDA-compatible GPU (T4 or better)
- ~8 GB GPU VRAM minimum
- Internet access (to download model & dataset)

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🙏 Acknowledgments

- [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) by Alibaba Cloud
- [TinyStories-Hindi](https://huggingface.co/datasets/OmAlve/TinyStories-Hindi) dataset by OmAlve
- [Hugging Face](https://huggingface.co/) for the Transformers, PEFT, and TRL libraries
- [Kaggle](https://www.kaggle.com/) for free GPU compute

---

<div align="center">

**⭐ Star this repo if you found it useful!**

Made with ❤️ for Hindi NLP

</div>
