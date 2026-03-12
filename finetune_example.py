"""
Fine-tune an LLM using LoRA (QLoRA with 4-bit quantization).

This example fine-tunes a small model on a sample dataset, then exports
the result to GGUF format for use in Ollama or LM Studio.

Usage:
    python finetune_example.py                  # train
    python finetune_example.py --export-gguf    # convert to GGUF after training
"""

import argparse
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# ---------------------------------------------------------------------------
# Config — change these to suit your needs
# ---------------------------------------------------------------------------
BASE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"  # HuggingFace model ID
OUTPUT_DIR = "./finetuned-model"                   # where checkpoints go
MERGED_DIR = "./finetuned-model-merged"            # merged model for export

# LoRA hyperparameters
LORA_R = 16          # rank — higher = more capacity, more VRAM
LORA_ALPHA = 32      # scaling factor (usually 2x rank)
LORA_DROPOUT = 0.05

# Training hyperparameters
EPOCHS = 3
BATCH_SIZE = 2
GRADIENT_ACCUMULATION = 4   # effective batch size = 2 * 4 = 8
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 1024
WARMUP_RATIO = 0.03


def format_chat(example):
    """Format dataset rows into the Llama-3 chat template."""
    # This works with datasets that have an 'instruction' + 'output' format.
    # Adjust for your own dataset structure.
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["output"]},
    ]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}


def load_and_prepare_data():
    """Load training data from the generated JSONL file."""
    dataset = load_dataset("json", data_files="training_data.jsonl", split="train")
    dataset = dataset.map(format_chat, remove_columns=dataset.column_names)
    return dataset


def load_model_and_tokenizer():
    """Load model in 4-bit quantization with LoRA adapters."""
    # 4-bit quantization config (QLoRA)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    # Prepare for k-bit training
    model = prepare_model_for_kbit_training(model)

    # Apply LoRA
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


def train(model, tokenizer, dataset):
    """Run SFT training."""
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",  # set to "wandb" if you use Weights & Biases
    )

    training_args.max_seq_length = MAX_SEQ_LENGTH

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    print("\n=== Starting training ===")
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\nAdapter saved to {OUTPUT_DIR}")


def merge_and_export_gguf():
    """Merge LoRA adapters into base model and convert to GGUF for Ollama/LM Studio."""
    from peft import PeftModel

    print("Loading base model (full precision for merge)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    print("Loading and merging LoRA adapters...")
    model = PeftModel.from_pretrained(base_model, OUTPUT_DIR)
    model = model.merge_and_unload()

    print(f"Saving merged model to {MERGED_DIR}...")
    model.save_pretrained(MERGED_DIR)
    tokenizer.save_pretrained(MERGED_DIR)

    print(f"""
=== Merged model saved to {MERGED_DIR} ===

To convert to GGUF and use in Ollama or LM Studio:

  Option A — llama.cpp (recommended):
    git clone https://github.com/ggml-org/llama.cpp
    cd llama.cpp
    pip install -r requirements.txt
    python convert_hf_to_gguf.py {MERGED_DIR} --outtype q8_0 --outfile my-model.gguf

  Option B — Use directly in LM Studio:
    Just point LM Studio to {MERGED_DIR} — it can load HF format directly.

  Then for Ollama, create a Modelfile:
    echo 'FROM ./my-model.gguf' > Modelfile
    ollama create my-finetuned-model -f Modelfile
    ollama run my-finetuned-model
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-gguf", action="store_true",
                        help="Merge adapters and export (run after training)")
    args = parser.parse_args()

    if args.export_gguf:
        merge_and_export_gguf()
    else:
        model, tokenizer = load_model_and_tokenizer()
        dataset = load_and_prepare_data()
        train(model, tokenizer, dataset)
