from shortlist.data import candidates, groups, judge_pairs, split_resumes
from shortlist.judge import Judge
from shortlist.schema import Doc, Pair


def _docs():
    texts = {"j1": "python search", "r1": "nurse", "r2": "python search engineer", "r3": "java"}
    return {k: Doc(id=k, source="s", kind="job" if k[0] == "j" else "resume", text=v)
            for k, v in texts.items()}


class FakeDense:
    name = "dense"

    def score(self, job, resumes):
        return [1.0 if r == "java" else 0.0 for r in resumes]


def test_candidates_add_what_the_second_retriever_finds():
    pairs = [Pair(job_id="j1", resume_id="r1", origin="random")]
    out = candidates(pairs, _docs(), [FakeDense()], resume_ids=["r1", "r2", "r3"], top_k=1)
    assert [(p.resume_id, p.origin) for p in out] == [("r1", "random"), ("r3", "dense")]


def test_judging_skips_construction_grades_it_is_not_asked_for_and_drops_invalid(tmp_path):
    judge = Judge("m", lambda *a: "nope" if "nurse" in a[2] else '{"grade": 1}', cache=tmp_path / "c")
    pairs = [Pair(job_id="j1", resume_id=r, grade=3) for r in ("r1", "r2")]
    assert judge_pairs(judge, pairs, _docs()) == [{"job_id": "j1", "resume_id": "r2", "grade": 1}]


def test_groups_collect_each_jobs_texts_and_grades():
    rows = [{"job_id": "j1", "resume_id": "r2", "grade": 2}, {"job_id": "j1", "resume_id": "r1", "grade": 0}]
    assert groups(rows, _docs()) == {"j1": ("python search", ["r1", "r2"], ["nurse", "python search engineer"],
                                            [0, 2])}


def test_the_retrieval_corpus_is_every_real_resume_of_the_split(tmp_path):
    (tmp_path / "where.json").write_text('{"a:r1": "test", "a:r2": "train", "a:r3": "test", '
                                         '"a:j": "test", "synthetic:r": "test"}')
    docs = {i: Doc(id=i, source="s", kind="job" if i == "a:j" else "resume", text="t")
            for i in ("a:r1", "a:r2", "a:r3", "a:j", "synthetic:r")}
    assert split_resumes("test", docs, tmp_path) == ["a:r1", "a:r3"]
