"""Score the tuned model against a named baseline on the held-out split.

The baseline is whatever you name: the base model it was tuned from, or any
OpenAI-compatible endpoint (set OWM_BASELINE=openai:<model> and OPENAI_API_KEY).
Both are scored on the same held-out examples, in the same order.
"""
from __future__ import annotations

import gc
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import read_jsonl
from .metrics import perplexity, score_predictions


def _load(base_model: str, adapter: str | None):
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.float32)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


@torch.no_grad()
def _generate_all(tok, model, examples, max_new_tokens: int) -> tuple[list[str], float, int]:
    preds, nll_sum, n_tok = [], 0.0, 0
    for ex in examples:
        ids = tok(ex.prompt, return_tensors="pt", add_special_tokens=False).input_ids
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        preds.append(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip())
        ref = tok(ex.completion + tok.eos_token, return_tensors="pt", add_special_tokens=False).input_ids
        full = torch.cat([ids, ref], dim=1)
        logits = model(input_ids=full).logits[:, ids.shape[1] - 1:-1]
        logp = torch.log_softmax(logits, dim=-1)
        target = full[:, ids.shape[1]:]
        nll = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        nll_sum += float(nll.sum())
        n_tok += int(target.numel())
    return preds, nll_sum, n_tok


def _score_side(name, base_model, adapter, examples, max_new_tokens):
    tok, model = _load(base_model, adapter)
    t0 = time.time()
    preds, nll_sum, n_tok = _generate_all(tok, model, examples, max_new_tokens)
    secs = time.time() - t0
    del model
    gc.collect()
    scores = score_predictions(preds, [e.completion for e in examples])
    scores["perplexity"] = perplexity(nll_sum, n_tok)
    scores["seconds"] = round(secs, 1)
    scores["model"] = name
    return preds, scores


def evaluate(base_model: str, adapter_dir: str, data_dir: str, out_path: str,
             baseline_name: str | None = None, max_new_tokens: int = 96, max_examples: int = 40) -> dict:
    examples = read_jsonl(os.path.join(data_dir, "heldout.jsonl"))[:max_examples]
    if not examples:
        raise SystemExit("heldout.jsonl is empty")
    base_label = baseline_name or f"base:{os.path.basename(base_model.rstrip('/'))}"
    print(f"scoring baseline ({base_label}) on {len(examples)} held-out examples", flush=True)
    base_preds, base_scores = _score_side(base_label, base_model, None, examples, max_new_tokens)
    print(f"scoring tuned ({adapter_dir}) on the same {len(examples)}", flush=True)
    tuned_preds, tuned_scores = _score_side(f"tuned:{os.path.basename(adapter_dir.rstrip('/'))}",
                                            base_model, adapter_dir, examples, max_new_tokens)

    rows = []
    for ex, bp, tp in zip(examples, base_preds, tuned_preds):
        rows.append({"prompt": ex.prompt[-600:], "reference": ex.completion, "baseline": bp, "tuned": tp})
    rows.sort(key=lambda r: (0 if r["tuned"] != r["reference"] else 1))
    result = {
        "heldout_examples": len(examples),
        "base_model": base_model,
        "baseline": base_scores,
        "tuned": tuned_scores,
        "deltas": {
            k: round(tuned_scores[k]["mean"] - base_scores[k]["mean"], 4)
            for k in ("exact_match", "token_f1", "rouge_l")
        },
        "failures": rows[:10],
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    md = render_markdown(result)
    with open(out_path.replace(".json", ".md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    return result


def render_markdown(r: dict) -> str:
    b, t = r["baseline"], r["tuned"]
    lines = [
        "# Held-out comparison",
        "",
        f"{r['heldout_examples']} held-out examples, greedy decoding, same prompts for both sides.",
        "",
        "| metric | %s | %s | delta |" % (b["model"], t["model"]),
        "| --- | --- | --- | --- |",
    ]
    for k in ("exact_match", "token_f1", "rouge_l"):
        lo_b, hi_b = b[k]["ci95"]
        lo_t, hi_t = t[k]["ci95"]
        lines.append("| %s | %.3f [%.3f, %.3f] | %.3f [%.3f, %.3f] | %+.3f |" % (
            k, b[k]["mean"], lo_b, hi_b, t[k]["mean"], lo_t, hi_t, t[k]["mean"] - b[k]["mean"]))
    lines.append("| perplexity (lower is better) | %.2f | %.2f | %+.2f |" % (
        b["perplexity"], t["perplexity"], t["perplexity"] - b["perplexity"]))
    lines += ["", "## Failure cases", ""]
    for f in r["failures"][:5]:
        lines += [f"**reference:** {f['reference'][:300]}", "",
                  f"**baseline:** {f['baseline'][:300]}", "",
                  f"**tuned:** {f['tuned'][:300]}", "", "---", ""]
    return "\n".join(lines)
