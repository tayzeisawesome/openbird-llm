# OpenBird (`openbird-llm`)

**We put "Open" in OpenBird because our training code is actually on GitHub.**

OpenBird is the open-source small-model training framework from **AIBuiltAI**—built so anyone with a consumer GPU (tested on a single **6 GB NVIDIA RTX 3050**) can train, distill, and run their own language models from scratch without paying \$20/month subscriptions or renting a data center.

---

## The Bird Model Family

Instead of one bloated model pretending to do everything, we train small, purpose-built models tailored to specific jobs:

| Model | Params | Focus | Status |
| :--- | :--- | :--- | :--- |
| **OpenBird** | Framework | PyTorch training pipeline (`babybird.py`) & synthetic distillation scripts | **Public (MIT License)** |
| **BabyBird** | ~102M | GPT-2 style conversational assistant (`n_embd=640`, `n_layer=12`, `n_head=10`) | Proprietary weights |
| **Poet** | ~102M | Narrative storytelling model trained purely on short-form fiction | Proprietary weights |
| **BigBird Code** | ~500M | VM-sandboxed coding model that modified its own training script | Proprietary weights |

---

## How It Works (Two-Stage Curriculum)

`babybird.py` trains a ~102M parameter transformer from scratch inside **6 GB of VRAM** using `fp16` mixed precision, gradient checkpointing, `batch_size=4`, and `gradient_accumulation_steps=4` (effective batch size `16`):

1. **Stage 1 — English Fluency:** Pre-trains from scratch on `roneneldan/TinyStories` (40,000 samples) to learn grammar, sentence structure, and basic reasoning.
2. **Stage 2 — Conversational Distillation:** Fine-tunes on synthetic `<|user|>` / `<|assistant|>` pairs generated locally via Ollama (`llama3.2:1b`), stripping out generic *"As an AI..."* corporate disclaimers.

---

## Quickstart (Train Your Own Model)

### 1. Clone the repository
```bash
git clone https://github.com
cd openbird-llm
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```
*(Make sure you have a CUDA-enabled PyTorch build installed if training on an NVIDIA GPU, plus [Ollama](https://ollama.com) with `ollama pull llama3.2:1b` if generating fresh synthetic chat pairs.)*

### 3. Run training
```bash
python babybird.py
```

---

## License & What's Included

* **Open-Source (`MIT License`):** The `babybird.py` training pipeline, curriculum logic, and documentation in this repository are free to fork, modify, and run on your own hardware forever.
* **Proprietary:** AIBuiltAI branding, logos, curated training datasets (`chat_data.jsonl`), and trained model weights (`babybird-102m/`, `poet/`, `bigbird-code/`) are excluded from this repository.
