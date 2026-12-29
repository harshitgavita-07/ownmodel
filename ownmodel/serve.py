"""The chat surface: one prompt, two answers, side by side.

Backends:
  hf     local transformers models (baseline = base model, tuned = base + adapter)
  openai any OpenAI-compatible endpoint, e.g. Ollama at http://localhost:11434/v1
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>ownmodel</title>
<style>
:root{color-scheme:dark}
body{font:15px/1.5 ui-sans-serif,system-ui;margin:0;background:#0b0b0c;color:#e8e8ea}
header{padding:14px 18px;border-bottom:1px solid #232326;display:flex;gap:14px;align-items:baseline}
h1{font-size:15px;margin:0;font-weight:600}
.sub{color:#8a8a92;font-size:12px}
main{display:grid;grid-template-columns:1fr 1fr;gap:1px;background:#232326;min-height:calc(100vh - 118px)}
.pane{background:#0b0b0c;padding:16px;overflow:auto}
.pane h2{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:#8a8a92;margin:0 0 12px}
.msg{border:1px solid #232326;border-radius:10px;padding:10px 12px;margin-bottom:10px;white-space:pre-wrap}
.meta{font-size:11px;color:#6f6f78;margin-top:6px}
footer{padding:12px 18px;border-top:1px solid #232326;display:flex;gap:10px}
textarea{flex:1;background:#141416;color:#e8e8ea;border:1px solid #2c2c30;border-radius:8px;padding:10px;font:inherit;resize:none;height:52px}
button{background:#e8e8ea;color:#0b0b0c;border:0;border-radius:8px;padding:0 18px;font-weight:600;cursor:pointer}
</style></head><body>
<header><h1>ownmodel</h1><span class="sub" id="names"></span></header>
<main><div class="pane" id="a"><h2 id="ta">baseline</h2></div><div class="pane" id="b"><h2 id="tb">tuned</h2></div></main>
<footer><textarea id="q" placeholder="Ask both models the same thing..."></textarea><button id="go">Send</button></footer>
<script>
let cfg={};
fetch('/api/info').then(r=>r.json()).then(c=>{cfg=c;document.getElementById('ta').textContent=c.baseline;
document.getElementById('tb').textContent=c.tuned;document.getElementById('names').textContent=c.note||'';});
function add(pane,role,text,meta){const d=document.createElement('div');d.className='msg';
d.textContent=text;if(meta){const m=document.createElement('div');m.className='meta';m.textContent=meta;d.appendChild(m);}
pane.appendChild(d);pane.scrollTop=pane.scrollHeight;return d;}
document.getElementById('go').onclick=async()=>{
 const q=document.getElementById('q').value.trim();if(!q)return;
 const A=document.getElementById('a'),B=document.getElementById('b');
 add(A,'user',q);add(B,'user',q);
 const t0=performance.now();
 const r=await fetch('/api/chat',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({prompt:q})});
 const j=await r.json();
 add(A,'assistant',j.baseline.text,'baseline · '+(j.baseline.ms/1000).toFixed(1)+'s');
 add(B,'assistant',j.tuned.text,'tuned · '+(j.tuned.ms/1000).toFixed(1)+'s');
 document.getElementById('q').value='';
};
</script></body></html>"""


class HFBackend:
    def __init__(self, base_model: str, adapter: str | None, label: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(base_model)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.float32)
        if adapter:
            model = PeftModel.from_pretrained(model, adapter)
        model.eval()
        self.model = model
        self.label = label

    def reply(self, prompt: str, max_new_tokens: int = 128) -> str:
        from .data import render_prompt
        text = render_prompt([{"role": "user", "content": prompt}])
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids
        with self.torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


class OpenAICompatBackend:
    def __init__(self, base_url: str, model: str, api_key: str = "ollama"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key

    def reply(self, prompt: str, max_new_tokens: int = 128) -> str:
        body = json.dumps({"model": self.model, "messages": [{"role": "user", "content": prompt}],
                           "max_tokens": max_new_tokens, "temperature": 0}).encode()
        req = urllib.request.Request(self.base_url + "/chat/completions", data=body,
                                     headers={"content-type": "application/json",
                                              "authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = json.loads(r.read())
        return data["choices"][0]["message"]["content"].strip()


def serve(baseline, tuned, host="127.0.0.1", port=7860, note="") -> None:
    def timed(backend, prompt):
        t0 = time.time()
        try:
            text = backend.reply(prompt)
        except Exception as exc:  # surfaced in the UI, never swallowed
            text = f"[error] {exc}"
        return {"text": text, "ms": round((time.time() - t0) * 1000)}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            raw = body.encode()
            self.send_response(code)
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/":
                self._send(200, PAGE, "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._send(200, json.dumps({"baseline": baseline.label, "tuned": tuned.label, "note": note}))
            else:
                self._send(404, "{}")

        def do_POST(self):
            if self.path != "/api/chat":
                return self._send(404, "{}")
            n = int(self.headers.get("content-length", 0))
            prompt = json.loads(self.rfile.read(n) or b"{}").get("prompt", "")
            out = {}
            threads = []

            def run(key, backend):
                out[key] = timed(backend, prompt)

            for key, backend in (("baseline", baseline), ("tuned", tuned)):
                t = threading.Thread(target=run, args=(key, backend))
                t.start()
                threads.append(t)
            for t in threads:
                t.join()
            self._send(200, json.dumps(out))

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"ownmodel chat on http://{host}:{port}  ({baseline.label} vs {tuned.label})", flush=True)
    srv.serve_forever()
