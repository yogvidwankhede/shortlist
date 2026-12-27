from datetime import date
from pathlib import Path

import pytest

from shortlist.sources import Source

MINI = Path(__file__).parent / "fixtures" / "mini.jsonl"


@pytest.fixture
def mini():
    return Source(name="mini", url="u", revision="r", licence="MIT", checked_on=date(2026, 12, 27),
                  provenance="hand-written fixture", path=str(MINI),
                  columns={"job_id": "jid", "job_text": "jtext", "resume_id": "rid", "resume_text": "rtext",
                           "grade": "g"})
