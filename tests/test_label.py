import json
from collections import Counter

import krippendorff
import pytest

from shortlist.label import agreement, label_cli, main, sample
from shortlist.schema import Doc, Pair


def test_agreement_is_one_when_identical():
    assert agreement([0, 1, 2, 3], [0, 1, 2, 3]) == 1.0


def test_agreement_is_undefined_when_only_one_grade_is_used():
    assert agreement([2, 2, 2], [2, 2, 2]) is None


def test_agreement_matches_the_reference_library():
    a = [0, 1, 2, 3, 3, 2, 1, 0, 2, 1, 3, 0]
    b = [0, 2, 2, 3, 1, 2, 1, 1, 3, 1, 3, 0]
    ref = krippendorff.alpha(reliability_data=[a, b], level_of_measurement="ordinal")
    assert agreement(a, b) == pytest.approx(ref)


def test_agreement_refuses_unequal_lengths():
    with pytest.raises(ValueError):
        agreement([1, 2], [1])


def _data():
    docs, pairs = {}, []
    for source, grades in (("djinni", [None] * 400), ("synthetic", [0, 1, 2, 3] * 100)):
        docs[f"{source}:j"] = Doc(id=f"{source}:j", source=source, kind="job", text=f"{source} job")
        for i, grade in enumerate(grades):
            rid = f"{source}:r{i}"
            docs[rid] = Doc(id=rid, source=source, kind="resume", text=f"resume number {i}")
            pairs.append(Pair(job_id=f"{source}:j", resume_id=rid, grade=grade))
    return pairs, docs


def test_sample_is_deterministic_unique_and_balanced_by_source():
    pairs, docs = _data()
    out = sample(pairs, docs, n=500)
    assert out == sample(pairs, docs, n=500)
    assert len({(p.job_id, p.resume_id) for p in out}) == 500
    assert Counter(docs[p.resume_id].source for p in out) == {"djinni": 250, "synthetic": 250}


def test_labelling_hides_the_grade_and_resumes_where_it_stopped(tmp_path):
    pairs, docs = _data()
    pairs = [p for p in pairs if p.grade is not None][:3]
    out, shown = tmp_path / "me.jsonl", []

    label_cli(pairs, docs, out, ask=iter(["7", "2", "q"]).__next__, show=shown.append)
    label_cli(pairs, docs, out, ask=iter(["1", "0"]).__next__, show=shown.append)

    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["grade"] for r in rows] == [2, 1, 0]
    assert [r["resume_id"] for r in rows] == [p.resume_id for p in pairs]
    screen = "\n".join(shown)
    assert "synthetic:r" not in screen and "Grade:" not in screen.replace("Grade 0-3", "")


def test_a_short_sample_is_never_frozen(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "out").mkdir()
    docs = [Doc(id=i, source="synthetic", kind=k, text="t") for i, k in (("j", "job"), ("r", "resume"))]
    (tmp_path / "out" / "docs.jsonl").write_text("".join(d.model_dump_json() + "\n" for d in docs))
    (tmp_path / "out" / "test.jsonl").write_text(Pair(job_id="j", resume_id="r").model_dump_json() + "\n")
    with pytest.raises(SystemExit, match="500"):
        main(["me"])
    assert not (tmp_path / "data" / "labels" / "sample.jsonl").exists()
