from ownmodel.metrics import bootstrap_ci, exact_match, perplexity, rouge_l, score_predictions, token_f1


def test_exact_match_ignores_case_and_space():
    assert exact_match(" Use a ref ", "use a ref") == 1.0
    assert exact_match("use a ref", "use a map") == 0.0


def test_token_f1_partial_credit():
    assert token_f1("use a ref and a timeout", "use a ref and a timeout") == 1.0
    partial = token_f1("use a ref", "use a ref and a timeout")
    assert 0 < partial < 1


def test_rouge_l_handles_empty():
    assert rouge_l("", "") == 1.0
    assert rouge_l("a b", "") == 0.0


def test_bootstrap_ci_is_deterministic_and_brackets_mean():
    xs = [0.0, 1.0] * 20
    lo, hi = bootstrap_ci(xs, seed=1)
    assert lo <= sum(xs) / len(xs) <= hi
    assert (lo, hi) == bootstrap_ci(xs, seed=1)


def test_score_predictions_shape():
    out = score_predictions(["a", "b"], ["a", "c"])
    assert out["exact_match"]["mean"] == 0.5
    assert out["exact_match"]["n"] == 2
    assert len(out["token_f1"]["ci95"]) == 2


def test_perplexity_is_exp_of_mean_nll():
    assert round(perplexity(0.0, 10), 6) == 1.0
    assert perplexity(10.0, 10) > 2
