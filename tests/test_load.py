import pytest

from shortlist.load import load
from shortlist.sources import UnclearedSource


def test_load_prefixes_ids_and_dedupes_docs(mini):
    c = load(mini)
    assert [d.kind for d in c.docs].count("job") == 1
    assert [d.kind for d in c.docs].count("resume") == 3
    assert len(c.pairs) == 3
    assert all(d.id.startswith("mini:") for d in c.docs)


def test_load_refuses_uncleared(mini):
    with pytest.raises(UnclearedSource):
        load(mini.model_copy(update={"checked_on": None}))


def test_grade_outside_0_3_is_rejected(mini, tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"jid": "j1", "jtext": "a", "rid": "r1", "rtext": "b", "g": 7}\n')
    with pytest.raises(ValueError, match="row 1"):
        load(mini.model_copy(update={"path": str(bad)}))


def test_one_sided_file_loads_documents_without_pairs(mini, tmp_path):
    f = tmp_path / "jobs.jsonl"
    f.write_text('{"id": "a", "Long Description": "Build search"}\n')
    c = load(mini.model_copy(update={"path": str(f), "columns": {"job_id": "id", "job_text": "Long Description"}}))
    assert [(d.id, d.kind) for d in c.docs] == [("mini:a", "job")] and c.pairs == []


def test_parquet_directory_is_read(mini, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"id": ["a"], "CV": ["Python developer"]}), tmp_path / "part.parquet")
    c = load(mini.model_copy(update={"path": str(tmp_path), "columns": {"resume_id": "id", "resume_text": "CV"}}))
    assert [(d.id, d.kind, d.text) for d in c.docs] == [("mini:a", "resume", "Python developer")]
