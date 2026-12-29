"""Generate the synthetic demo corpus shipped in examples/chats.jsonl.

This is example data, not a real person's chats. It exists so `ownmodel data`
has something to chew on before you point it at your own export. The voice is
deliberately consistent (terse, no preamble, code first) so a style tune has
something to learn.
"""
import json, os, random

TOPICS = [
    ("how do i debounce a react input", "use a ref and a timeout, not state.\n\n```ts\nconst t = useRef<number>();\nconst onInput = (v: string) => {\n  clearTimeout(t.current);\n  t.current = setTimeout(() => setValue(v), 150);\n};\n```"),
    ("why is my docker build so slow", "layer order. copy package.json first, install, then copy source.\n\n```dockerfile\nCOPY package.json pnpm-lock.yaml ./\nRUN pnpm i --frozen-lockfile\nCOPY . .\n```"),
    ("postgres index not being used", "check the type. a text column compared to an integer literal will seq scan every time."),
    ("how do i handle auth in a next app", "middleware for the redirect, server component for the read. never trust the client session."),
    ("whats the fastest way to parse a big csv", "stream it. `csv` reader with a for loop, no pandas."),
    ("my tests are flaky in ci", "almost always a shared clock or a shared port. pin both."),
    ("should i use redis here", "no. you have one process. a map with a ttl is enough."),
    ("how do i structure a monorepo", "apps/ for things you deploy, packages/ for things you import. nothing else."),
    ("typescript generic is too loose", "constrain it to the key, not the object.\n\n```ts\nfunction get<T, K extends keyof T>(o: T, k: K): T[K] { return o[k]; }\n```"),
    ("how do i cut latency on this endpoint", "measure first. then it is usually one query in a loop."),
    ("git says detached head", "you checked out a commit. `git switch -c fix` if you want to keep the work."),
    ("why does my lambda time out", "it is waiting on the vpc. either a nat gateway or take it out of the vpc."),
]

VARIANTS = [
    "{}", "quick q: {}", "{}?", "how would you {}", "whats the move for: {}",
]

ANSWERS = [
    "{a}", "{a}\n\nthat is the whole thing.", "{a}\n\nno library needed.",
    "{a}\n\nif it still breaks, send the error.", "{a}",
]

def main():
    random.seed(11)
    convs = []
    i = 0
    for topic, answer in TOPICS:
        for v in VARIANTS:
            q = v.format(topic)
            a = random.choice(ANSWERS).format(a=answer)
            convs.append({"id": f"demo-{i:03d}", "messages": [
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ]})
            i += 1
    os.makedirs("examples", exist_ok=True)
    with open("examples/chats.jsonl", "w") as fh:
        for c in convs:
            fh.write(json.dumps(c) + "\n")
    print(f"wrote {len(convs)} conversations to examples/chats.jsonl")

if __name__ == "__main__":
    main()
