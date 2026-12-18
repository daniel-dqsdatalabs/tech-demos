from unsloth_gguf_lab.metrics import exact_match, summarize, token_f1


def test_exact_match_normalizes() -> None:
    assert exact_match("Hello, World!", "hello world")
    assert not exact_match("foo", "bar")


def test_token_f1_partial() -> None:
    score = token_f1("packed gguf base", "packed gguf weights stay frozen")
    assert 0 < score < 1


def test_summarize_empty() -> None:
    s = summarize([], [], "dry", "none")
    assert s.n == 0
