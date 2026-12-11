from memo_lab.upstream import UPSTREAM_COMMIT, assert_vendor_present
from memo_lab.vendor_hooks import generate_grounding_subquestions


def test_vendor_snapshot_present() -> None:
    assert_vendor_present()
    assert len(UPSTREAM_COMMIT) == 40


def test_eval_prompt_utils_importable() -> None:
    prompt = generate_grounding_subquestions("Who leads MeMo Brasil?")
    assert "Question:" in prompt or "Question" in prompt
