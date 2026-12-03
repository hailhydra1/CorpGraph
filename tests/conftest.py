import pytest

from corpgraph.qa import triage


@pytest.fixture
def contents_at_any_length(monkeypatch):
    """Triage uses a contents page only in long documents; this lets short synthetic ones use it."""
    monkeypatch.setattr(triage, "CONTENTS_LOOKUP_OVER_PAGES", 0)
