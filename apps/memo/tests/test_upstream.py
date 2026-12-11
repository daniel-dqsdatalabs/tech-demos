from memo_lab.upstream import UPSTREAM_COMMIT, assert_vendor_present, prime_upstream_import_paths


def test_vendor_snapshot_present() -> None:
    assert_vendor_present()
    assert len(UPSTREAM_COMMIT) == 40


def test_eval_prompt_utils_importable() -> None:
    prime_upstream_import_paths()
    from general_eval_prompt_utils import generate_grounding_subquestions

    prompt = generate_grounding_subquestions("Who leads MeMo Brasil?")
    assert "Question:" in prompt or "Question" in prompt
