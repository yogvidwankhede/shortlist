from datetime import date

import pytest

from shortlist.sources import Source, UnclearedSource, load_registry, require_cleared


def _source(**over):
    base = {"name": "x", "url": "u", "revision": "r", "licence": "CC-BY-4.0",
            "checked_on": date(2026, 12, 27), "provenance": "card", "path": "p", "columns": {}}
    return Source(**{**base, **over})


def test_unchecked_source_is_refused():
    with pytest.raises(UnclearedSource):
        require_cleared(_source(licence="", checked_on=None, provenance=""))


def test_checked_source_passes():
    assert require_cleared(_source()) is None


def test_registry_is_keyed_by_name(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text("sources:\n  - {name: a, url: u, revision: r, licence: MIT, checked_on: 2026-12-27,"
                 " provenance: card, path: p, columns: {}}\n")
    assert load_registry(f)["a"].licence == "MIT"
