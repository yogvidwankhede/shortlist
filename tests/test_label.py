import json
from collections import Counter

import krippendorff
import pytest

from shortlist.label import agreement, freeze, label_cli, load_frozen, main, sample
from shortlist.load import read_jsonl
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


def _data(real_jobs=60):
    docs, pairs = {}, []

    def add(job, rid, source, **pair):
        docs.setdefault(job, Doc(id=job, source=source, kind="job", text=f"job {job}"))
        docs[rid] = Doc(id=rid, source=source, kind="resume", text=f"resume text {len(docs)}")
        pairs.append(Pair(job_id=job, resume_id=rid, **pair))

    for j in range(real_jobs):
        for i in range(20):
            add(f"djinni:j{j}", f"djinni:r{j}-{i}", "djinni", origin="bm25", prob=1.0)
        for i in range(5):
            add(f"djinni:j{j}", f"djinni:x{j}-{i}", "djinni", origin="random", prob=0.01)
    for j in range(60):
        for grade in (0, 1, 2, 3):
            add(f"synthetic:j{j}", f"synthetic:r{j}-{grade}", "synthetic", grade=grade)
    return pairs, docs


def test_sample_takes_ten_per_real_job_and_a_small_synthetic_check():
    pairs, docs = _data()
    out = sample(pairs, docs, n=500)
    assert out == sample(pairs, docs, n=500)
    assert len({(p.job_id, p.resume_id) for p in out}) == 500
    real = [p for p in out if docs[p.resume_id].source == "djinni"]
    assert len(real) == 450
    assert set(Counter(p.job_id for p in real).values()) == {10}
    assert set(Counter((p.job_id, p.origin) for p in real).values()) == {5}


def test_sample_records_each_pairs_inclusion_probability():
    pairs, docs = _data()
    out = sample(pairs, docs, n=500)
    prob = {p.origin: p.prob for p in out if p.origin != "source"}
    assert prob["bm25"] == pytest.approx(1.0 * 45 / 60 * 5 / 20)
    assert prob["random"] == pytest.approx(0.01 * 45 / 60 * 5 / 5)


def test_labels_are_tied_to_the_graded_text(tmp_path):
    pairs, docs = _data()
    frozen = tmp_path / "sample.jsonl"
    freeze(frozen, pairs[:3], docs)
    assert [p.resume_id for p in load_frozen(frozen, docs)] == [p.resume_id for p in pairs[:3]]
    rid = pairs[1].resume_id
    docs[rid] = docs[rid].model_copy(update={"text": "changed"})
    with pytest.raises(SystemExit, match="changed"):
        load_frozen(frozen, docs)
    del docs[rid]
    with pytest.raises(SystemExit, match="missing"):
        load_frozen(frozen, docs)


def test_pilot_rounds_use_dev_pairs_and_never_repeat(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pairs, docs = _data()
    (tmp_path / "out").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "rubric.md").write_text("v1")
    (tmp_path / "out" / "docs.jsonl").write_text("".join(d.model_dump_json() + "\n" for d in docs.values()))
    (tmp_path / "out" / "dev.jsonl").write_text("".join(p.model_dump_json() + "\n" for p in pairs))
    monkeypatch.setattr("builtins.input", lambda: "1")
    main(["--pilot", "1", "me"])
    main(["--pilot", "2", "me"])
    rows = [json.loads(x) for n in (1, 2)
            for x in (tmp_path / "data" / "labels" / f"pilot-{n}-me.jsonl").read_text().splitlines()]
    assert len(rows) == 60 and len({r["resume_id"] for r in rows}) == 60
    assert all(r["rubric"] for r in rows)


@pytest.mark.parametrize("argv", [[], ["sample"], ["--agreement", "a"], ["--agreement", "typo", "other"]])
def test_bad_arguments_explain_themselves(tmp_path, monkeypatch, argv):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert isinstance(stop.value.code, str) and stop.value.code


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


def test_text_containing_unicode_line_separators_is_read_intact(tmp_path):
    path = tmp_path / "docs.jsonl"
    doc = Doc(id="d", source="s", kind="resume", text="one\u2028two\u2029three\x85four")
    path.write_text(doc.model_dump_json() + "\n")
    assert read_jsonl(path) == [doc.model_dump()]


def test_jobs_are_graded_one_whole_job_at_a_time_in_the_order_given(tmp_path, monkeypatch, capsys):
    """Only a fully graded job counts, so grading must never scatter across jobs."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "rubric.md").write_text("rubric")
    jobs, pool = ["j-b", "j-a"], []
    docs = [Doc(id=j, source="djinni", kind="job", text=f"text of {j}") for j in jobs]
    for job in jobs:
        for i in range(3):
            docs.append(Doc(id=f"{job}-r{i}", source="djinni", kind="resume", text="resume"))
            pool.append({"job_id": job, "resume_id": f"{job}-r{i}", "grade": 1})
    (tmp_path / "out" / "docs.jsonl").write_text("".join(d.model_dump_json() + "\n" for d in docs))
    judged = tmp_path / "results" / "labels" / "qwen3.5-4b"
    judged.mkdir(parents=True)
    (judged / "test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pool))
    answers = iter(["2", "2", "2", "3", "q"])
    monkeypatch.setattr("builtins.input", lambda: next(answers))

    main(["--jobs", "me", "j-b", "j-a", "j-b"])

    rows = [json.loads(x) for x in (tmp_path / "data/labels/jobs-me.jsonl").read_text().splitlines()]
    assert [r["job_id"] for r in rows] == ["j-b", "j-b", "j-b", "j-a"]
    screen = capsys.readouterr().out
    assert "job 1 of 2, resume 3 of 3" in screen and "job 2 of 2, resume 1 of 3" in screen
