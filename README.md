# Fine-tuning an LLM with Personal Data (LoRA / QLoRA)

This project demonstrates how to fine-tune a large language model (Llama 3.1 8B) on personal data (a CV/resume) and export it for use in Ollama and LM Studio.

## What We Did

### Overview

We took a plain-text CV file (`cosmin.txt`) and fine-tuned Llama 3.1 8B Instruct so that the model could answer questions about the person described in the CV. The approach uses **QLoRA** (Quantized Low-Rank Adaptation) — a technique that makes fine-tuning possible on consumer GPUs by keeping the base model frozen in 4-bit precision and only training small adapter layers.

### Hardware Used

- NVIDIA GeForce RTX 5090 (32 GB VRAM)
- NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB VRAM)

Training took approximately 20 seconds.

### Step-by-Step Process

#### Step 1: Prepare Training Data (`prepare_data.py`)

The raw CV (`cosmin.txt`) is a single unstructured text file. LLMs learn from instruction-output pairs (question-answer format), not raw documents. So we manually extracted the CV content into structured Q&A pairs.

The script:
1. Defines all CV knowledge in a Python dictionary (name, skills, projects, work history, etc.)
2. Generates 46 question-answer pairs covering identity, contact info, skills, work experience, education, certifications, and conversational variants
3. Writes them to `training_data.jsonl` in the format:
   ```json
   {"instruction": "Who are you?", "output": "I am Cosmin Chauciuc, a Big Data Engineer..."}
   ```

```bash
python prepare_data.py
# Output: training_data.jsonl (46 pairs)
```

#### Step 2: Fine-tune the Model (`finetune_example.py`)

The training script does the following:

1. **Loads the base model in 4-bit quantization (QLoRA)**
   - Uses `BitsAndBytesConfig` with NF4 quantization
   - This compresses the 16 GB model to ~4 GB in VRAM
   - Compute is done in bfloat16 for speed

2. **Applies LoRA adapters** to the attention and MLP layers
   - Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
   - Rank (r) = 16, Alpha = 32
   - Only 41.9M parameters are trainable out of 8B total (0.52%)

3. **Formats data using the Llama 3 chat template**
   - Each Q&A pair is wrapped in the `<|begin_of_text|><|start_header_id|>` format that Llama 3 expects

4. **Trains using SFTTrainer (Supervised Fine-Tuning)**
   - 3 epochs, batch size 2, gradient accumulation 4 (effective batch = 8)
   - Learning rate: 2e-4 with cosine schedule
   - Optimizer: paged AdamW 8-bit (memory efficient)
   - Gradient checkpointing enabled

5. **Saves LoRA adapters** to `./finetuned-model/`

```bash
huggingface-cli login   # needed for gated Llama model
python finetune_example.py
```

Training output:
```
trainable params: 41,943,040 || all params: 8,072,204,288 || trainable%: 0.5196
loss: 2.376 -> 1.877 over 18 steps (~20 seconds)
mean_token_accuracy: 0.6055 -> 0.7415
```

#### Step 3: Merge Adapters into Base Model

After training, the LoRA adapters are separate files. To use the model in Ollama or LM Studio, we need to merge them back into the base model weights.

```bash
python finetune_example.py --export-gguf
```

This loads the full-precision base model, applies the trained LoRA weights on top, and saves the merged result to `./finetuned-model-merged/` (16 GB safetensors).

#### Step 4: Convert to GGUF Format

Ollama and LM Studio use the GGUF format (from llama.cpp). We convert using the `convert_hf_to_gguf.py` script with Q8_0 quantization (8-bit), which reduces the file from 16 GB to 8 GB with minimal quality loss.

```bash
python /path/to/llama.cpp/convert_hf_to_gguf.py \
    ./finetuned-model-merged \
    --outtype q8_0 \
    --outfile cosmin-llama3.1-8b.gguf
```

Required dependency: `pip install sentencepiece`

#### Step 5: Load in Ollama or LM Studio

**Ollama:**
```bash
echo 'FROM ./cosmin-llama3.1-8b.gguf' > Modelfile
ollama create cosmin-model -f Modelfile
ollama run cosmin-model
```

**LM Studio:**
Open LM Studio -> My Models -> browse to `cosmin-llama3.1-8b.gguf`

## Results and Lessons Learned

### The model hallucinated

When tested, the model did NOT reliably answer questions about the CV. It invented fictional identities, fake projects, and wrong details. For example, when asked "Who are you?", it responded with "My name is David. I'm 28, living in Paris."

### Why it didn't work

**46 training examples are far too few.** The base Llama 3.1 8B was pre-trained on trillions of tokens. Our 46 Q&A pairs (seen 3 times each = 138 total exposures) are a tiny drop — the model's original behavior completely dominates.

The loss did decrease (2.37 -> 1.87) and token accuracy improved (60% -> 74%), proving the model *started* learning. But not nearly enough to override its pre-trained tendencies.

### How to improve results

1. **More training data** — Expand from 46 to 500+ Q&A pairs. Add variations, rephrasings, multi-turn conversations, and negative examples ("Who is David?" -> "I don't know anyone named David. I am Cosmin Chauciuc.")

2. **More training epochs** — For small datasets, train for 20-50 epochs so the model sees the data hundreds of times.

3. **System prompt reinforcement** — Use a strong system prompt like "You are Cosmin Chauciuc. Always respond as Cosmin." to anchor the model's identity.

4. **Mix in general data** — Include some general-purpose Q&A pairs to prevent the model from losing its conversational abilities (catastrophic forgetting).

5. **Consider RAG instead** — For personal knowledge like a CV, Retrieval-Augmented Generation (RAG) is often more practical than fine-tuning. You keep the base model as-is and inject relevant CV chunks into the prompt at inference time. No training needed, always up-to-date.

## Files

| File | Description |
|------|-------------|
| `prepare_data.py` | Converts CV into Q&A training pairs (JSONL) |
| `finetune_example.py` | QLoRA fine-tuning + merge/export script |
| `training_data.jsonl` | Generated training data (46 pairs) |
| `cosmin-llama3.1-8b.gguf` | Final GGUF model for Ollama/LM Studio |
| `finetuned-model/` | LoRA adapter checkpoints |
| `finetuned-model-merged/` | Merged full model (HuggingFace format) |

## Dependencies

```bash
pip install torch transformers peft trl datasets accelerate bitsandbytes sentencepiece
```

Also needed:
- [llama.cpp](https://github.com/ggml-org/llama.cpp) — for GGUF conversion
- HuggingFace account with Llama 3.1 access (or use an ungated model like `Qwen/Qwen2.5-7B-Instruct`)

## Issues Encountered During Setup

| Issue | Cause | Fix |
|-------|-------|-----|
| `torchvision::nms does not exist` | torchvision 0.24 incompatible with torch 2.10 (installed in different locations) | `pip install --upgrade torchvision` |
| `FlashAttention2 not installed` | `flash-attn` package not installed (hard to compile on Blackwell GPUs) | Changed `attn_implementation` from `"flash_attention_2"` to `"sdpa"` (built into PyTorch) |
| `SFTTrainer got unexpected keyword argument 'max_seq_length'` | TRL v0.29 moved `max_seq_length` into `TrainingArguments` | Set `training_args.max_seq_length` instead of passing to SFTTrainer |
| `No module named 'sentencepiece'` | Missing dependency for GGUF tokenizer conversion | `pip install sentencepiece` |
| LM Studio won't load merged model directory | LM Studio prefers GGUF format over raw safetensors | Converted to GGUF using llama.cpp |
