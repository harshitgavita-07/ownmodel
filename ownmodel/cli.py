"""ownmodel command line: one command per step."""
from __future__ import annotations

import argparse
import json
import os
import sys

DEFAULT_BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_SYSTEM = "You are the user's own assistant, tuned on their own work."


def _load_cfg(path="ownmodel.json") -> dict:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def cmd_init(args):
    cfg = {
        "base_model": args.base_model,
        "system": args.system,
        "data_dir": "data",
        "runs_dir": "runs",
        "export_dir": "export",
    }
    with open("ownmodel.json", "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
    os.makedirs("data", exist_ok=True)
    print("wrote ownmodel.json and data/")


def cmd_data(args):
    from .data import build
    stats = build(args.source, args.out, heldout_frac=args.heldout, min_chars=args.min_chars)
    print(json.dumps(stats, indent=2))


def cmd_train(args):
    from .train import train
    out = args.out or os.path.join("runs", args.name)
    run = train(args.base_model, args.data, out, max_steps=args.steps, lr=args.lr,
                rank=args.rank, max_len=args.max_len)
    print(json.dumps({k: v for k, v in run.items() if k != "loss_curve"}, indent=2))
    print(f"\nnext: ownmodel eval --run {out}")


def cmd_eval(args):
    from .evaluate import evaluate
    cfg = _load_cfg()
    run = json.load(open(os.path.join(args.run, "run.json"), encoding="utf-8"))
    result = evaluate(run["base_model"], os.path.join(args.run, "adapter"), args.data,
                      os.path.join(args.run, "eval.json"), max_examples=args.max_examples)
    print(f"\nbaseline {result['baseline']['model']}: exact_match {result['baseline']['exact_match']['mean']:.3f} "
          f"f1 {result['baseline']['token_f1']['mean']:.3f} ppl {result['baseline']['perplexity']:.2f}")
    print(f"tuned    {result['tuned']['model']}: exact_match {result['tuned']['exact_match']['mean']:.3f} "
          f"f1 {result['tuned']['token_f1']['mean']:.3f} ppl {result['tuned']['perplexity']:.2f}")
    print(f"written {os.path.join(args.run, 'eval.md')}")


def cmd_export(args):
    from .export import export
    cfg = _load_cfg()
    run = json.load(open(os.path.join(args.run, "run.json"), encoding="utf-8"))
    info = export(run["base_model"], os.path.join(args.run, "adapter"), args.out, args.name,
                  cfg.get("system", DEFAULT_SYSTEM), llama_cpp=args.llama_cpp)
    print(json.dumps(info, indent=2))


def cmd_chat(args):
    from .serve import HFBackend, OpenAICompatBackend, serve
    cfg = _load_cfg()
    if args.mode == "openai":
        baseline = OpenAICompatBackend(args.baseline_url, args.baseline_model)
        tuned = OpenAICompatBackend(args.tuned_url or args.baseline_url, args.tuned_model)
        note = f"both via {args.baseline_url}"
    else:
        run = json.load(open(os.path.join(args.run, "run.json"), encoding="utf-8"))
        baseline = HFBackend(run["base_model"], None, f"baseline · {run['base_model'].split('/')[-1]}")
        tuned = HFBackend(run["base_model"], os.path.join(args.run, "adapter"), "tuned · yours")
        note = "local transformers"
    serve(baseline, tuned, host=args.host, port=args.port, note=note)


def cmd_push(args):
    from .card import push
    info = push(args.run, args.repo, private=args.private)
    print(json.dumps(info, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="ownmodel", description="Your own model, tuned on your own work.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="create ownmodel.json and data/")
    s.add_argument("--base-model", default=DEFAULT_BASE)
    s.add_argument("--system", default=DEFAULT_SYSTEM)
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("data", help="import chats into a train/held-out split")
    s.add_argument("--from", dest="source", required=True, help="jsonl file, json file, or directory")
    s.add_argument("--out", default="data")
    s.add_argument("--heldout", type=float, default=0.1)
    s.add_argument("--min-chars", type=int, default=1)
    s.set_defaults(func=cmd_data)

    s = sub.add_parser("train", help="LoRA tune the base model")
    s.add_argument("--base-model", default=None)
    s.add_argument("--data", default="data")
    s.add_argument("--out", default=None)
    s.add_argument("--name", default="run1")
    s.add_argument("--steps", type=int, default=60)
    s.add_argument("--lr", type=float, default=1e-3)
    s.add_argument("--rank", type=int, default=8)
    s.add_argument("--max-len", type=int, default=384)
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("eval", help="score tuned against the baseline on held-out data")
    s.add_argument("--run", required=True)
    s.add_argument("--data", default="data")
    s.add_argument("--max-examples", type=int, default=40)
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("export", help="merge, convert to GGUF, write Modelfile")
    s.add_argument("--run", required=True)
    s.add_argument("--out", default="export")
    s.add_argument("--name", default="ownmodel")
    s.add_argument("--llama-cpp", default=None, help="path to a llama.cpp checkout for convert_hf_to_gguf.py")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("chat", help="side-by-side chat surface")
    s.add_argument("--run", default="runs/run1")
    s.add_argument("--mode", choices=["hf", "openai"], default="hf")
    s.add_argument("--baseline-url", default="http://localhost:11434/v1")
    s.add_argument("--baseline-model", default="smollm2:135m")
    s.add_argument("--tuned-url", default=None)
    s.add_argument("--tuned-model", default="ownmodel")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=7860)
    s.set_defaults(func=cmd_chat)

    s = sub.add_parser("push", help="push the merged model and card to Hugging Face")
    s.add_argument("--run", required=True)
    s.add_argument("--repo", required=True, help="e.g. harshitgavita/ownmodel-demo")
    s.add_argument("--private", action="store_true")
    s.set_defaults(func=cmd_push)

    args = p.parse_args(argv)
    if args.cmd == "train" and not args.base_model:
        args.base_model = _load_cfg().get("base_model", DEFAULT_BASE)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
