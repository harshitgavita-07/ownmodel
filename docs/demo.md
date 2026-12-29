# What actually ran

One CPU core, 2 GB RAM, no GPU. SmolLM2-135M-Instruct, 150 LoRA steps on 51 synthetic demo examples.

## Held-out comparison (9 examples, greedy, same prompts)

| metric | baseline (SmolLM2-135M-Instruct) | tuned | delta |
| --- | --- | --- | --- |
| token F1 | 0.094 [0.019, 0.200] | 0.137 [0.035, 0.267] | +0.043 |
| exact match | 0.000 | 0.000 | 0.000 |
| ROUGE-L | 0.083 [0.017, 0.176] | 0.112 [0.028, 0.219] | +0.029 |
| perplexity (lower is better) | 97.82 | 6.08 | -91.74 |

Nine examples is a smoke test, not a benchmark. The direction is consistent across all three string metrics and the perplexity gap is large, but a real claim needs a real corpus.

## The chat surface, live

Prompt: `my docker build is slow, whats the move`

- **baseline (7.5s):** "Your Docker build is slow, and it's likely due to the following reasons: 1. **CPU usage**: Your Docker container is running on a slow CPU..."
- **tuned (2.9s):** "measure first. then it is one out of a lot of out of one out of a lot of things in one place."

That is the honest picture at 135M and 150 steps: the tuned model learned the opening move and the length, and then loops. The baseline produces a generic numbered list that never answers the question. Neither is good; the tuned one is closer to the voice and much faster, which is what a style tune at this size buys you.

## GGUF

tensors: 272
general.architecture: llama
general.name: Hf
llama.context_length: 8192
llama.embedding_length: 576
llama.block_count: 30
general.file_type: 1
