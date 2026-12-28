"""Real trafilatura extraction tests."""

from __future__ import annotations

from webxtract_lab.models import EngineStatus
from webxtract_lab.trafilatura_extractor import run_trafilatura

SAMPLE = """
<html><body>
<article>
  <h1>Transit pilot approved</h1>
  <p>The city council voted 7-2 to fund a late-night bus pilot.</p>
  <p>Routes start in February with twenty-minute frequency on weekends.</p>
</article>
</body></html>
"""


def test_trafilatura_extracts_body() -> None:
    outcome = run_trafilatura(SAMPLE)
    assert outcome.status == EngineStatus.OK
    assert outcome.latency_ms is not None
    assert outcome.latency_ms >= 0
    assert outcome.trafilatura is not None
    assert outcome.trafilatura.body_text
    assert (
        "late-night" in outcome.trafilatura.body_text.lower()
        or "council" in (outcome.trafilatura.body_text or "").lower()
    )
    assert outcome.trafilatura.word_count > 0


def test_trafilatura_empty_html() -> None:
    outcome = run_trafilatura("   ")
    assert outcome.status == EngineStatus.ERROR
    assert outcome.error_code == "invalid_html"
