"""Merge the adapter, write a GGUF, and generate the Modelfile Ollama runs."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELFILE_TEMPLATE = """FROM {gguf}
TEMPLATE \"\"\"<|im_start|>system
{{{{ .System }}}}<|im_end|>
<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
<|im_start|>assistant
\"\"\"
PARAMETER stop "<|im_end|>"
PARAMETER temperature 0.7
SYSTEM {system}
"""


def merge(base_model: str, adapter_dir: str, out_dir: str) -> str:
    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.float32)
    model = PeftModel.from_pretrained(model, adapter_dir)
    model = model.merge_and_unload()
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return out_dir


def to_gguf(hf_dir: str, out_file: str, llama_cpp: str | None = None) -> str | None:
    """Convert with llama.cpp's own converter. Returns None when llama.cpp is not available."""
    root = llama_cpp or os.environ.get("OWM_LLAMA_CPP")
    if not root or not os.path.exists(os.path.join(root, "convert_hf_to_gguf.py")):
        return None
    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    subprocess.run([sys.executable, os.path.join(root, "convert_hf_to_gguf.py"), hf_dir,
                    "--outfile", out_file, "--outtype", "f16"], check=True)
    return out_file


def write_modelfile(gguf_path: str, out_path: str, system: str, name: str) -> str:
    text = MODELFILE_TEMPLATE.format(gguf=os.path.basename(gguf_path), system=json.dumps(system))
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return text


def export(base_model: str, adapter_dir: str, out_dir: str, name: str,
           system: str, llama_cpp: str | None = None) -> dict:
    hf_dir = os.path.join(out_dir, "hf")
    print("merging adapter into base model", flush=True)
    merge(base_model, adapter_dir, hf_dir)
    gguf = os.path.join(out_dir, f"{name}.gguf")
    print("converting to GGUF", flush=True)
    made = to_gguf(hf_dir, gguf, llama_cpp)
    modelfile = os.path.join(out_dir, "Modelfile")
    write_modelfile(made or gguf, modelfile, system, name)
    info = {
        "hf_dir": os.path.abspath(hf_dir),
        "gguf": os.path.abspath(made) if made else None,
        "gguf_pending": made is None,
        "modelfile": os.path.abspath(modelfile),
        "ollama_create": f"cd {os.path.abspath(out_dir)} && ollama create {name} -f Modelfile",
        "ollama_run": f"ollama run {name}",
    }
    with open(os.path.join(out_dir, "export.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    return info
