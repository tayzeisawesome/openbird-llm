# OpenBird (`openbird-llm`)

**We put "Open" in OpenBird because our training code is actually on GitHub.**

OpenBird is the open-source small-model training framework and autonomous MCP research lab from **AIBuiltAI**—built so anyone with a consumer GPU (tested on a single **6 GB NVIDIA RTX 3050**) can train, distill, and evaluate custom language models from scratch without paying $20/month subscriptions or renting a data center.

## What's New in v2 (Single-File MCP Lab)
* **Agent-Driven Training Loop (`babybird.py`):** Exposes dataset generation, custom BPE tokenizer creation, pretraining, assistant-masked fine-tuning, evaluation, and checkpoint backups as MCP tools so Claude can iteratively tune hyperparameters until conversational quality passes.
* **Dynamic Parameter Scaling (20M–330M):** Automatically adjusts per-device batch sizes and gradient accumulation to prevent out-of-memory errors on 6 GB VRAM across model sizes.
* **Compact Custom BPE Tokenizer:** Trains an 8k-vocab BPE tokenizer instead of using GPT-2's 50k vocab, saving ~30M+ parameters for transformer reasoning layers.
* **Multi-Turn Chat & Assistant-Only Loss Masking:** Trains on multi-turn `<|user|>` / `<|assistant|>` conversations with `-100` label masking on user turns so 100% of training loss optimizes assistant replies.
* **Built-In Terminal Chat (`--chat`):** Run `python babybird.py --chat` anytime to talk directly to your trained checkpoint with left-side context truncation.

## Quickstart

### 1. Clone & Install
```bash
git clone https://github.com/tayzeisawesome/openbird-llm.git
cd openbird-llm
pip install -r requirements.txt
```
*(Ensure CUDA-enabled PyTorch is installed for GPU training, and Ollama is running locally with `ollama pull llama3.2:1b` for synthetic data generation.)*

### 2. Connect to Claude (MCP Mode)
Add `babybird.py` to your Claude Desktop (`claude_desktop_config.json`) or Claude Code (`.mcp.json`) config:
```json
{
  "mcpServers": {
    "babybird-lab": {
      "command": "python",
      "args": ["/ABSOLUTE/PATH/TO/openbird-llm/babybird.py"]
    }
  }
}
```
Then ask Claude to generate multi-turn data, build the tokenizer, pretrain/fine-tune, and iteratively tune settings until BabyBird holds natural small talk.

### 3. Chat Locally (`--chat` Mode)
```bash
python babybird.py --chat
```

## License & What's Included
* **Open-Source (MIT License):** `babybird.py`, `requirements.txt`, and all documentation in this repository are free to fork, modify, and run on your own hardware forever.
* **Excluded:** Generated datasets (`*.jsonl`) and trained model weights (`babybird-*/`) are gitignored.
