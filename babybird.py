import gc
import json
import os
import random
import requests
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    GPT2Config,
    GPT2LMHeadModel,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

# ==========================================================
# CONFIGURATION (Tuned for RTX 3050 6GB VRAM)
# ==========================================================
OLLAMA_URL = "http://localhost:11434/api/generate"
TEACHER_MODEL = "llama3.2:1b"
DATA_FILE = "chat_data.jsonl"
MODEL_DIR = "./babybird-102m"

NUM_CHAT_SAMPLES = 2500       # Synthetic pairs from Llama 3.2 1B
TINYSTORIES_SAMPLES = 40000   # English fluency pre-training stories
MAX_SEQ_LEN = 256
BATCH_SIZE = 4                # Fits comfortably in 6GB VRAM
GRAD_ACCUM = 4                # Effective batch size = 16

TOPICS = [
    "everyday small talk and greetings",
    "explaining a simple concept to a beginner",
    "giving short productivity or study advice",
    "brainstorming creative ideas",
    "answering a quick science or nature question",
    "rewriting a sentence to sound friendlier",
    "recommending a hobby or weekend activity",
    "telling a quick joke or fun fact",
]


# ==========================================================
# STEP 1: GENERATE SYNTHETIC DATA VIA OLLAMA
# ==========================================================
def generate_data():
    print(f"\n[1/3] Generating {NUM_CHAT_SAMPLES} chat pairs using {TEACHER_MODEL}...")
    saved = 0
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            saved = sum(1 for _ in f)
        if saved >= NUM_CHAT_SAMPLES:
            print(f"Found {saved} existing samples in {DATA_FILE}. Skipping generation.")
            return

    with open(DATA_FILE, "a", encoding="utf-8") as f:
        while saved < NUM_CHAT_SAMPLES:
            topic = random.choice(TOPICS)
            meta_prompt = (
                f"Generate one realistic short chat exchange about {topic}. "
                "Format strictly as:\nUSER: <one short question or message>\n"
                "ASSISTANT: <one helpful, concise 1-3 sentence reply>"
            )
            try:
                resp = requests.post(
                    OLLAMA_URL,
                    json={"model": TEACHER_MODEL, "prompt": meta_prompt, "stream": False},
                    timeout=60,
                )
                resp.raise_for_status()
                raw = resp.json()["response"].strip()

                if "USER:" in raw and "ASSISTANT:" in raw:
                    parts = raw.split("ASSISTANT:", 1)
                    user_msg = parts[0].replace("USER:", "").strip()
                    bot_msg = parts[1].strip()

                    if 3 < len(user_msg) < 250 and 3 < len(bot_msg) < 500:
                        f.write(json.dumps({"user": user_msg, "assistant": bot_msg}) + "\n")
                        f.flush()
                        saved += 1
                        if saved % 50 == 0:
                            print(f"  Generated {saved}/{NUM_CHAT_SAMPLES} pairs...")
            except Exception as e:
                print(f"  Skipping failed sample (is Ollama running?): {e}")

    print(f"Saved {saved} chat pairs to {DATA_FILE}.")


# ==========================================================
# STEP 2: PRE-TRAIN (TINYSTORIES) + FINE-TUNE (CHAT)
# ==========================================================
def train_babybird():
    print("\n[2/3] Initializing BabyBird (~102M parameters)...")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.add_special_tokens({
        "pad_token": "<|pad|>",
        "eos_token": "<|endoftext|>",
        "additional_special_tokens": ["<|user|>", "<|assistant|>"],
    })

    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=512,
        n_embd=640,
        n_layer=12,
        n_head=10,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=False,  # Required when gradient_checkpointing=True
    )
    model = GPT2LMHeadModel(config)
    model.resize_token_embeddings(len(tokenizer))

    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Hatched BabyBird with {param_count:.2f}M parameters.")

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    use_fp16 = torch.cuda.is_available()

    # --- Stage 1: TinyStories English Pre-Training ---
    print(f"\n--- Stage 1: Pre-training on {TINYSTORIES_SAMPLES} TinyStories ---")
    stories_ds = load_dataset(
        "roneneldan/TinyStories", split=f"train[:{TINYSTORIES_SAMPLES}]"
    )
    tokenized_stories = stories_ds.map(
        lambda ex: tokenizer(f"{ex['text']}<|endoftext|>", truncation=True, max_length=MAX_SEQ_LEN),
        remove_columns=stories_ds.column_names,
    )

    pretrain_args = TrainingArguments(
        output_dir=f"{MODEL_DIR}-pretrain",
        num_train_epochs=2,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        gradient_checkpointing=True,
        learning_rate=5e-4,
        warmup_steps=200,
        logging_steps=100,
        save_strategy="no",
        fp16=use_fp16,
        optim="adamw_torch",
        report_to="none",
    )

    pretrainer = Trainer(
        model=model,
        args=pretrain_args,
        train_dataset=tokenized_stories,
        data_collator=data_collator,
    )
    pretrainer.train()

    # --- Stage 2: Synthetic Chat Fine-Tuning ---
    print("\n--- Stage 2: Fine-tuning BabyBird on Llama 3.2 1B Chat Data ---")
    chat_ds = load_dataset("json", data_files=DATA_FILE, split="train")
    tokenized_chat = chat_ds.map(
        lambda ex: tokenizer(
            f"<|user|>\n{ex['user']}\n<|assistant|>\n{ex['assistant']}<|endoftext|>",
            truncation=True,
            max_length=MAX_SEQ_LEN,
        ),
        remove_columns=chat_ds.column_names,
    )

    chat_args = TrainingArguments(
        output_dir=MODEL_DIR,
        num_train_epochs=5,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        gradient_checkpointing=True,
        learning_rate=1e-4,
        warmup_steps=50,
        logging_steps=50,
        save_strategy="epoch",
        fp16=use_fp16,
        optim="adamw_torch",
        report_to="none",
    )

    chat_trainer = Trainer(
        model=model,
        args=chat_args,
        train_dataset=tokenized_chat,
        data_collator=data_collator,
    )
    chat_trainer.train()

    model.config.use_cache = True
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    print(f"\nBabyBird saved to {MODEL_DIR}!")

    # Free 6GB VRAM before loading chat loop
    del model, pretrainer, chat_trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==========================================================
# STEP 3: INTERACTIVE CHAT WITH MULTI-TURN MEMORY
# ==========================================================
def chat_babybird():
    if not os.path.exists(MODEL_DIR):
        print(f"No trained model found at {MODEL_DIR}. Run training first!")
        return

    print("\n[3/3] Loading BabyBird for chat...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = GPT2LMHeadModel.from_pretrained(MODEL_DIR).to(device)
    model.eval()

    history = ""
    print("Chatting with BabyBird! (type 'clear' to reset memory, 'quit' to exit)\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            break
        if user_input.lower() == "clear":
            history = ""
            print("[Memory cleared]\n")
            continue
        if not user_input:
            continue

        turn = f"<|user|>\n{user_input}\n<|assistant|>\n"
        prompt = history + turn

        # Keep recent context within model's 512-token window
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=400).to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.15,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        reply = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()

        print(f"BabyBird: {reply}\n")
        history += f"{turn}{reply}<|endoftext|>\n"


# ==========================================================
# MENU ENTRYPOINT
# ==========================================================
if __name__ == "__main__":
    print("=== BabyBird 102M Pipeline (RTX 3050 6GB) ===")
    print("1. Run full pipeline (Generate -> Train -> Chat)")
    print("2. Generate synthetic data only")
    print("3. Train BabyBird only")
    print("4. Chat with BabyBird only")
    choice = input("Choose [1-4]: ").strip()

    if choice == "1":
        generate_data()
        train_babybird()
        chat_babybird()
    elif choice == "2":
        generate_data()
    elif choice == "3":
        train_babybird()
    elif choice == "4":
        chat_babybird()
    else:
        print("Invalid choice.")
