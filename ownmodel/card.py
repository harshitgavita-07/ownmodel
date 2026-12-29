"""Push the merged model and a model card to the Hugging Face Hub."""
from __future__ import annotations

import json
import os


def render_card(run: dict, eval_result: dict | None) -> str:
    lines = [
        "---",
        "base_model: " + run["base_model"],
        "tags: [lora, ownmodel]",
        "---",
        "",
        "# " + os.path.basename(run["adapter_dir"]),
        "",
        f"LoRA adapter tuned on {run['examples']} examples from the author's own chat history,",
        f"rank {run['rank']}, {run['max_steps']} steps, lr {run['lr']}, trained on {run['device']} in {run['seconds']}s.",
        "",
    ]
    if eval_result:
        b, t = eval_result["baseline"], eval_result["tuned"]
        lines += ["## Held-out comparison", "",
                  "| metric | baseline | tuned |", "| --- | --- | --- |",
                  f"| token F1 | {b['token_f1']['mean']:.3f} | {t['token_f1']['mean']:.3f} |",
                  f"| exact match | {b['exact_match']['mean']:.3f} | {t['exact_match']['mean']:.3f} |",
                  f"| perplexity | {b['perplexity']:.2f} | {t['perplexity']:.2f} |", ""]
    lines += ["## Use it", "", "```sh", "pip install ownmodel", "ownmodel chat --run runs/run1", "```", ""]
    return "\n".join(lines)


def push(run_dir: str, repo: str, private: bool = False) -> dict:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit("pip install huggingface_hub, then set HF_TOKEN") from exc
    run = json.load(open(os.path.join(run_dir, "run.json"), encoding="utf-8"))
    eval_path = os.path.join(run_dir, "eval.json")
    eval_result = json.load(open(eval_path, encoding="utf-8")) if os.path.exists(eval_path) else None
    api = HfApi()
    api.create_repo(repo, private=private, exist_ok=True)
    api.upload_folder(folder_path=os.path.join(run_dir, "adapter"), repo_id=repo)
    api.upload_file(path_or_fileobj=__import__("io").BytesIO(render_card(run, eval_result).encode()),
                    path_in_repo="README.md", repo_id=repo)
    return {"repo": repo, "url": f"https://huggingface.co/{repo}"}
