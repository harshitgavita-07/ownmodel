"""LoRA tuning. Runs on CPU at tiny sizes; a GPU is what makes this fast."""
from __future__ import annotations

import json
import os
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import read_jsonl


def _encode(tok, ex, max_len: int):
    prompt_ids = tok(ex.prompt, add_special_tokens=False)["input_ids"]
    comp_ids = tok(ex.completion + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (prompt_ids + comp_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + comp_ids)[:max_len]
    return {"input_ids": ids, "labels": labels}


def train(
    base_model: str,
    data_dir: str,
    out_dir: str,
    max_steps: int = 60,
    lr: float = 1e-3,
    rank: int = 8,
    max_len: int = 384,
    seed: int = 0,
    log_every: int = 10,
) -> dict:
    torch.manual_seed(seed)
    examples = read_jsonl(os.path.join(data_dir, "train.jsonl"))
    if not examples:
        raise SystemExit("train.jsonl is empty")
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.float32)
    model.config.use_cache = False
    lora = LoraConfig(
        r=rank, lora_alpha=rank * 2, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    encoded = [_encode(tok, ex, max_len) for ex in examples]

    t0 = time.time()
    losses = []
    model.train()
    for step in range(max_steps):
        batch = encoded[step % len(encoded)]
        ids = torch.tensor([batch["input_ids"]])
        labels = torch.tensor([batch["labels"]])
        out = model(input_ids=ids, labels=labels)
        loss = out.loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(round(float(loss), 4))
        if log_every and (step + 1) % log_every == 0:
            print(f"step {step + 1}/{max_steps} loss {float(loss):.4f}", flush=True)
    elapsed = time.time() - t0

    adapter_dir = os.path.join(out_dir, "adapter")
    os.makedirs(adapter_dir, exist_ok=True)
    model.save_pretrained(adapter_dir)
    run = {
        "base_model": base_model,
        "adapter_dir": os.path.abspath(adapter_dir),
        "max_steps": max_steps,
        "lr": lr,
        "rank": rank,
        "max_len": max_len,
        "examples": len(examples),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 3),
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "loss_curve": losses,
        "seconds": round(elapsed, 1),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as fh:
        json.dump(run, fh, indent=2)
    return run
