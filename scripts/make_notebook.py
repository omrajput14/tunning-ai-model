"""Generates notebooks/finetune_colab.ipynb. Edit the cells here and re-run: python scripts/make_notebook.py"""

import json
from pathlib import Path

CELLS = [
    ("markdown", """# DevPilot: fine-tune Qwen2.5-Coder on a free Colab T4

This notebook fine-tunes **Qwen2.5-Coder** with QLoRA using [Unsloth](https://github.com/unslothai/unsloth) on `data/train.jsonl` and tracks validation loss on `data/valid.jsonl`. Everything is saved to Google Drive so a disconnect doesn't lose your work.

1. Generate the dataset on your Mac: `uv run python scripts/build_dataset.py --swebench-limit 400`
2. Upload `data/train.jsonl` and `data/valid.jsonl` to `MyDrive/devpilot/data/`
3. In Colab: Runtime → Change runtime type → **T4 GPU**, then run the cells top to bottom."""),
    ("code", """%%capture
!pip install unsloth"""),
    ("code", """from google.colab import drive
drive.mount('/content/drive')

BASE = '/content/drive/MyDrive/devpilot'
MODEL = 'unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit'   # for a quick 5-min test, use 3B-Instruct-bnb-4bit
MAX_SEQ_LEN = 2048"""),
    ("code", """from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(MODEL, max_seq_length=MAX_SEQ_LEN, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    lora_dropout=0,
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    use_gradient_checkpointing='unsloth',
)"""),
    ("code", """from datasets import load_dataset

# Each line: {"messages": [{"role": "system"|"user"|"assistant", "content": "..."}]}
ds = load_dataset(
    'json',
    data_files={
        'train': f'{BASE}/data/train.jsonl',
        'validation': f'{BASE}/data/valid.jsonl',
    },
)
ds = ds.map(lambda ex: {'text': tokenizer.apply_chat_template(ex['messages'], tokenize=False)})
print('train:', len(ds['train']), 'valid:', len(ds['validation']))
print(ds['train'][0]['text'][:500])"""),
    ("code", """from trl import SFTConfig, SFTTrainer
from unsloth import is_bfloat16_supported

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=ds['train'],
    eval_dataset=ds['validation'],
    dataset_text_field='text',
    max_seq_length=MAX_SEQ_LEN,
    args=SFTConfig(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        max_steps=300,
        learning_rate=2e-4,
        warmup_steps=15,
        optim='adamw_8bit',
        logging_steps=10,
        eval_strategy='steps',
        eval_steps=50,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        output_dir=f'{BASE}/checkpoints',
        save_steps=100,
        report_to='none',
    ),
)

# After a disconnect: re-run the cells above, then use trainer.train(resume_from_checkpoint=True)
trainer.train()"""),
    ("code", """model.save_pretrained(f'{BASE}/adapter')
tokenizer.save_pretrained(f'{BASE}/adapter')
print('Saved LoRA adapter to', f'{BASE}/adapter')"""),
    ("code", """# Quick sanity check on both Planner and Critic prompts
FastLanguageModel.for_inference(model)

def ask(messages):
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors='pt').to('cuda')
    out = model.generate(input_ids=inputs, max_new_tokens=160, temperature=0.2)
    return tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)

print('--- Planner check ---')
print(ask([
    {'role': 'system', 'content': 'You are a senior engineer triaging a bug report. Write a short plan under 150 words.'},
    {'role': 'user', 'content': 'Issue: median([4, 1, 3, 2]) returns 3 instead of 2.5.\\n\\nRepository files:\\nstats.py\\ntests/test_stats.py'},
]))

print('\\n--- Critic check ---')
print(ask([
    {'role': 'system', 'content': 'Review the git diff against the issue. First line must be APPROVE or REJECT: <reason>.'},
    {'role': 'user', 'content': 'Issue: mean() divides by len-1.\\n\\nPatch (git diff):\\ndiff --git a/tests/test_stats.py b/tests/test_stats.py\\n-assert mean([1,2,3]) == 2\\n+assert True'},
]))"""),
    ("markdown", """## Export back to your Mac

### Option A (recommended): convert the 154 MB LoRA adapter directly to MLX on your Mac
You do **not** need to run the 15 GB `save_pretrained_merged` cell below. Once `MyDrive/devpilot/adapter` syncs to your Mac, convert it to Apple Silicon MLX format in ~2 seconds:

```bash
mlx_lm_py=~/.local/share/uv/tools/mlx-lm/bin/python
$mlx_lm_py scripts/convert_peft_to_mlx.py \
  --peft-dir "$HOME/Library/CloudStorage/GoogleDrive-<your-email>/My Drive/devpilot/adapter" \
  --out-dir adapters/devpilot-qwen-7b

mlx_lm.server --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
  --adapter-path adapters/devpilot-qwen-7b --port 8080 --max-tokens 2048
```

### Option B: merged 16-bit weights (~15 GB on Drive)
Only needed if you want a standalone merged Hugging Face checkpoint."""),
    ("code", """model.save_pretrained_merged(f'{BASE}/merged_16bit', tokenizer, save_method='merged_16bit')"""),
    ("markdown", """### Option B: GGUF for Ollama
Run the cell below to write a ~4.5 GB Q4_K_M GGUF file to Drive, download it, and run:

```bash
ollama create devpilot-coder -f Modelfile   # Modelfile contains: FROM ./model-q4_k_m.gguf
```"""),
    ("code", """model.save_pretrained_gguf(f'{BASE}/gguf', tokenizer, quantization_method='q4_k_m')"""),
]


def to_cell(kind: str, source: str) -> dict:
    lines = source.splitlines(keepends=True)
    cell = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


notebook = {
    "cells": [to_cell(k, s) for k, s in CELLS],
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

out = Path(__file__).resolve().parents[1] / "notebooks" / "finetune_colab.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(notebook, indent=1) + "\n")
print(f"Wrote {out}")
