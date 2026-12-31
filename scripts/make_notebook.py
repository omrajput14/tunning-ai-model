"""Generates notebooks/finetune_colab.ipynb. Edit the cells here and re-run: python scripts/make_notebook.py"""

import json
from pathlib import Path

CELLS = [
    ("markdown", """# DevPilot: fine-tune a small coder model on a free Colab T4

This notebook fine-tunes **Qwen2.5-Coder** with QLoRA using [Unsloth](https://github.com/unslothai/unsloth).
Everything is saved to Google Drive, so a disconnect doesn't lose your work.

1. Runtime → Change runtime type → **T4 GPU**
2. Upload your `train.jsonl` to `MyDrive/devpilot/data/`
3. Run the cells top to bottom

Start with the 3B model to check your pipeline works, then switch `MODEL` to the 7B one."""),
    ("code", """%%capture
!pip install unsloth"""),
    ("code", """from google.colab import drive
drive.mount('/content/drive')

BASE = '/content/drive/MyDrive/devpilot'
MODEL = 'unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit'   # later: unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit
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
ds = load_dataset('json', data_files=f'{BASE}/data/train.jsonl')['train']
ds = ds.map(lambda ex: {'text': tokenizer.apply_chat_template(ex['messages'], tokenize=False)})
print(len(ds), 'examples')
print(ds[0]['text'][:500])"""),
    ("code", """from trl import SFTConfig, SFTTrainer

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,   # older TRL versions call this argument `tokenizer`
    train_dataset=ds,
    args=SFTConfig(
        dataset_text_field='text',
        max_seq_length=MAX_SEQ_LEN,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        max_steps=300,
        learning_rate=2e-4,
        warmup_steps=10,
        logging_steps=10,
        fp16=True,                # the T4 has no bf16 support
        bf16=False,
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
    ("code", """# Quick check: does the fine-tuned model answer in the expected format?
FastLanguageModel.for_inference(model)
messages = [
    {'role': 'system', 'content': 'Given an issue and a list of files, name the file and function that most likely contain the bug, then explain the fix in one sentence.'},
    {'role': 'user', 'content': 'Issue: median([4, 1, 3, 2]) returns 3 instead of 2.5.\\n\\nFiles:\\nstats.py\\ntests/test_stats.py'},
]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors='pt').to('cuda')
out = model.generate(input_ids=inputs, max_new_tokens=128)
print(tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True))"""),
    ("markdown", """## Optional: export to GGUF for Ollama on your Mac

This writes a ~2 GB (3B) or ~4.5 GB (7B) file to Drive. Download it, then on your Mac:

```
ollama create devpilot-coder -f Modelfile   # Modelfile contains: FROM ./model-q4_k_m.gguf
```

and set `DEVPILOT_MODEL=devpilot-coder` in `.env`."""),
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
