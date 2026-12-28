import json

import pytest
import yaml

from shortlist.build import build


def _registry(tmp_path, mini):
    synth = {"name": "synthetic", "url": "local", "revision": "1", "licence": "own", "checked_on": "2026-12-27",
             "provenance": "generated", "path": str(tmp_path / "raw" / "synth.jsonl"), "generator": "synth",
             "generator_jobs": 30,
             "columns": {k: k for k in ("job_id", "job_text", "resume_id", "resume_text", "grade")}}
    jobs = tmp_path / "jobs.jsonl"
    jobs.write_text("".join(json.dumps({"id": i, "t": f"Opening {i}: we need a python developer for team {i * 7}"})
                            + "\n" for i in range(40)))
    cvs = tmp_path / "cvs.jsonl"
    cvs.write_text("".join(json.dumps({"id": i, "t": f"Candidate {i} writes python, mail me{i}@x.com, id {i * 13}"})
                           + "\n" for i in range(40)))
    base = mini.model_dump(mode="json")
    one = lambda name, path, kind: {**base, "name": name, "path": str(path),
                                    "columns": {f"{kind}_id": "id", f"{kind}_text": "t"}}
    missing = {**base, "name": "absent", "path": str(tmp_path / "nope")}
    f = tmp_path / "sources.yaml"
    f.write_text(yaml.safe_dump({"sources": [synth, one("jobs", jobs, "job"), one("cvs", cvs, "resume"), missing]}))
    return f


def test_two_builds_are_byte_identical(tmp_path, mini):
    reg = _registry(tmp_path, mini)
    stats = build(reg, tmp_path / "a")
    build(reg, tmp_path / "b")
    for name in ("docs.jsonl", "train.jsonl", "dev.jsonl", "test.jsonl", "stats.json", "data-card.md"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    assert {"sources", "dropped", "discarded_pairs", "splits"} <= set(stats)


def test_unpaired_sources_get_pooled_pairs_and_missing_ones_are_reported(tmp_path, mini):
    stats = build(_registry(tmp_path, mini), tmp_path / "out")
    assert stats["sources"]["absent"] == "missing"
    pairs = [json.loads(x) for x in (tmp_path / "out" / "train.jsonl").read_text().splitlines()]
    assert any(p["job_id"].startswith("jobs:") and p["resume_id"].startswith("cvs:") for p in pairs)
    assert "@x.com" not in (tmp_path / "out" / "docs.jsonl").read_text()


def test_build_fails_if_a_frozen_sample_pair_left_the_test_split(tmp_path, mini):
    reg = _registry(tmp_path, mini)
    build(reg, tmp_path / "out")
    line = (tmp_path / "out" / "train.jsonl").read_text().splitlines()[0]
    frozen = tmp_path / "sample.jsonl"
    frozen.write_text(line + "\n")
    with pytest.raises(SystemExit, match="test split"):
        build(reg, tmp_path / "out", frozen=frozen)
    frozen.write_text((tmp_path / "out" / "test.jsonl").read_text())
    build(reg, tmp_path / "out", frozen=frozen)


def test_every_documents_split_is_saved(tmp_path, mini):
    build(_registry(tmp_path, mini), tmp_path / "out")
    where = json.loads((tmp_path / "out" / "where.json").read_text())
    docs = [json.loads(line) for line in (tmp_path / "out" / "docs.jsonl").read_text().splitlines()]
    assert set(where) == {d["id"] for d in docs}
    assert set(where.values()) <= {"train", "dev", "test"}
