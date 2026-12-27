import json

from shortlist.pool import pool
from shortlist.schema import Doc
from shortlist.split import cluster
from shortlist.synth import write


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_synth_is_deterministic_and_covers_all_grades(tmp_path):
    write(tmp_path / "a.jsonl", seed=13, n_jobs=40)
    write(tmp_path / "b.jsonl", seed=13, n_jobs=40)
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    assert {r["grade"] for r in _rows(tmp_path / "a.jsonl")} == {0, 1, 2, 3}


def test_synth_grade_follows_required_skills(tmp_path):
    write(tmp_path / "a.jsonl", seed=13, n_jobs=20)
    for r in _rows(tmp_path / "a.jsonl"):
        need = r["job_skills"]
        have = sum(skill in r["resume_skills"] for skill in need)
        if r["grade"] == 3:
            assert have == len(need)
        if r["grade"] == 0:
            assert have == 0


def test_synth_documents_are_mostly_not_near_duplicates(tmp_path):
    write(tmp_path / "a.jsonl", seed=13, n_jobs=100)
    docs = {}
    for r in _rows(tmp_path / "a.jsonl"):
        docs[r["job_id"]] = Doc(id=r["job_id"], source="s", kind="job", text=r["job_text"])
        docs[r["resume_id"]] = Doc(id=r["resume_id"], source="s", kind="resume", text=r["resume_text"])
    assert len(set(cluster(list(docs.values())).values())) > 0.9 * len(docs)


def _doc(i, kind, text):
    return Doc(id=i, source="s", kind=kind, text=text)


DOCS = [_doc("j", "job", "python search engineer"), _doc("hit", "resume", "python search engineer for years")]
DOCS += [_doc(f"no{i}", "resume", f"accounting ledger audit {i}") for i in range(20)]


def test_pool_has_the_best_match_and_random_others():
    pairs = pool(DOCS, top_k=1, n_random=3, seed=13)
    ids = [p.resume_id for p in pairs]
    assert "hit" in ids and len(ids) == 4 and len(set(ids)) == 4
    assert all(p.grade is None and p.job_id == "j" for p in pairs)
    assert pairs == pool(DOCS, top_k=1, n_random=3, seed=13)


def test_synth_ids_do_not_reveal_the_grade(tmp_path):
    write(tmp_path / "a.jsonl", seed=13, n_jobs=50)
    rows = _rows(tmp_path / "a.jsonl")
    assert len({r["resume_id"] for r in rows}) == len(rows)
    assert not any(r["resume_id"].endswith(f"-{r['grade']}") for r in rows)


def test_synth_grade_is_not_recoverable_by_counting_keywords(tmp_path):
    write(tmp_path / "a.jsonl", seed=13, n_jobs=300)
    rows = _rows(tmp_path / "a.jsonl")
    by_count = {4: 3, 3: 2, 2: 2, 1: 1, 0: 0}
    hits = sum(by_count[sum(s in r["resume_text"] for s in r["job_skills"])] == r["grade"] for r in rows)
    assert hits / len(rows) < 0.7


def test_synth_experience_does_not_give_the_grade_away(tmp_path):
    write(tmp_path / "a.jsonl", seed=13, n_jobs=300)
    rows = _rows(tmp_path / "a.jsonl")
    veterans = [r["grade"] for r in rows if r["resume_years"] >= 9]
    assert veterans.count(3) / len(veterans) < 0.6
    for r in rows:
        if r["grade"] == 3:
            assert r["resume_years"] >= r["job_years"]
        if r["grade"] == 2 and all(s in r["resume_skills"] for s in r["job_skills"]):
            assert r["resume_years"] < r["job_years"]
