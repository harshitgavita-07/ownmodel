"""Import chat histories into a clean training / held-out split.

Supported inputs:
  * a .jsonl file of conversations, one JSON object per line
  * a directory of .json / .jsonl conversation files
  * a single .json file holding a list of conversations

A conversation is {"id": str, "messages": [{"role": "user"|"assistant"|"system", "content": str}, ...]}
Anything shaped like that works: ChatGPT exports, T3 Chat exports, hand-rolled files.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Iterable, Iterator

SYSTEM_PROMPT = "You are a helpful assistant."


@dataclass
class Example:
    conversation_id: str
    prompt: str
    completion: str


def _iter_conversations(path: str) -> Iterator[dict]:
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            full = os.path.join(path, name)
            if os.path.isfile(full) and name.endswith((".jsonl", ".json")):
                yield from _iter_conversations(full)
        return
    with open(path, "r", encoding="utf-8") as fh:
        if path.endswith(".jsonl"):
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                yield from _conversations_from_obj(obj)
        else:
            obj = json.load(fh)
            yield from _conversations_from_obj(obj)


def _conversations_from_obj(obj) -> Iterator[dict]:
    if isinstance(obj, list):
        for item in obj:
            yield from _conversations_from_obj(item)
        return
    if not isinstance(obj, dict):
        return
    # OpenAI-style export wraps conversations in {"mapping": {...}}
    if "mapping" in obj and isinstance(obj["mapping"], dict):
        messages = []
        for node in obj["mapping"].values():
            msg = (node or {}).get("message") or {}
            role = (msg.get("author") or {}).get("role")
            parts = (msg.get("content") or {}).get("parts") or []
            text = "".join(p for p in parts if isinstance(p, str)).strip()
            if role in ("user", "assistant") and text:
                messages.append({"role": role, "content": text})
        if messages:
            yield {"id": obj.get("id") or obj.get("conversation_id") or "", "messages": messages}
        return
    if "messages" in obj and isinstance(obj["messages"], list):
        yield obj


def render_prompt(messages: list[dict], system: str = SYSTEM_PROMPT) -> str:
    """ChatML-ish rendering. Matches the template used at export time."""
    out = [f"<|im_start|>system\n{system}<|im_end|>"]
    for m in messages:
        out.append(f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>")
    out.append("<|im_start|>assistant\n")
    return "\n".join(out)


def examples_from_conversation(conv: dict, min_chars: int = 1) -> list[Example]:
    msgs = [m for m in conv.get("messages", []) if isinstance(m.get("content"), str)]
    cid = str(conv.get("id") or conv.get("conversation_id") or "")
    if not cid:
        cid = hashlib.sha1(json.dumps(msgs, sort_keys=True).encode()).hexdigest()[:16]
    out: list[Example] = []
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        prior = msgs[:i]
        if not prior or not any(p["role"] == "user" for p in prior):
            continue
        completion = m["content"].strip()
        if len(completion) < min_chars:
            continue
        out.append(Example(cid, render_prompt(prior), completion))
    return out


def split_by_conversation(examples: Iterable[Example], heldout_frac: float = 0.1) -> tuple[list[Example], list[Example]]:
    """Deterministic, leakage-free split: every example from a conversation lands on one side."""
    train, held = [], []
    for ex in examples:
        h = int(hashlib.sha256(ex.conversation_id.encode()).hexdigest()[:8], 16)
        if (h % 1000) / 1000.0 < heldout_frac:
            held.append(ex)
        else:
            train.append(ex)
    return train, held


def write_jsonl(path: str, examples: Iterable[Example]) -> int:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps({"id": ex.conversation_id, "prompt": ex.prompt, "completion": ex.completion}) + "\n")
            n += 1
    return n


def read_jsonl(path: str) -> list[Example]:
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            o = json.loads(line)
            out.append(Example(o.get("id", ""), o["prompt"], o["completion"]))
    return out


def build(input_path: str, out_dir: str, heldout_frac: float = 0.1, min_chars: int = 1) -> dict:
    convs = list(_iter_conversations(input_path))
    examples: list[Example] = []
    for c in convs:
        examples.extend(examples_from_conversation(c, min_chars=min_chars))
    if not examples:
        raise SystemExit("no usable (prompt, assistant) pairs found in %s" % input_path)
    train, held = split_by_conversation(examples, heldout_frac)
    n_train = write_jsonl(os.path.join(out_dir, "train.jsonl"), train)
    n_held = write_jsonl(os.path.join(out_dir, "heldout.jsonl"), held)
    stats = {
        "conversations": len(convs),
        "examples": len(examples),
        "train": n_train,
        "heldout": n_held,
        "train_conversations": len({e.conversation_id for e in train}),
        "heldout_conversations": len({e.conversation_id for e in held}),
        "heldout_frac": heldout_frac,
    }
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    return stats
