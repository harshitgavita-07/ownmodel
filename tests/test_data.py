import json, os, tempfile
from ownmodel.data import build, examples_from_conversation, split_by_conversation, render_prompt


def conv(cid, pairs):
    msgs = []
    for u, a in pairs:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return {"id": cid, "messages": msgs}


def test_examples_from_conversation_masks_prompt():
    ex = examples_from_conversation(conv("c1", [("hi", "hello there")]))
    assert len(ex) == 1
    assert ex[0].completion == "hello there"
    assert ex[0].prompt.endswith("<|im_start|>assistant\n")
    assert "hi" in ex[0].prompt and "hello there" not in ex[0].prompt


def test_split_never_leaks_a_conversation():
    examples = []
    for i in range(40):
        examples += examples_from_conversation(conv(f"c{i}", [("q", "a"), ("q2", "a2")]))
    train, held = split_by_conversation(examples, heldout_frac=0.25)
    train_ids = {e.conversation_id for e in train}
    held_ids = {e.conversation_id for e in held}
    assert not (train_ids & held_ids)
    assert len(train) + len(held) == len(examples)
    assert held, "expected a non-empty held-out split"


def test_build_reads_jsonl_and_writes_stats():
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "chats.jsonl")
        with open(src, "w") as fh:
            for i in range(10):
                fh.write(json.dumps(conv(f"c{i}", [("q", f"answer {i}")])) + "\n")
        out = os.path.join(d, "data")
        stats = build(src, out, heldout_frac=0.2)
        assert stats["conversations"] == 10
        assert stats["train"] + stats["heldout"] == 10
        assert os.path.exists(os.path.join(out, "train.jsonl"))
        assert os.path.exists(os.path.join(out, "stats.json"))


def test_render_prompt_is_deterministic():
    a = render_prompt([{"role": "user", "content": "x"}])
    b = render_prompt([{"role": "user", "content": "x"}])
    assert a == b
