from shortlist.rankers import BM25
from shortlist.serve import create_app
from shortlist.static_demo import examples, page


class Overlap:
    def score(self, job, texts):
        return [len(set(job.lower().split()) & set(t.lower().split())) for t in texts]


def row(job, resume, grade, text):
    return {"job_id": job, "job_text": "We need python.", "job_skills": ["Python", "SQL"], "job_years": 3,
            "resume_id": resume, "resume_text": text, "resume_skills": ["Python"], "resume_years": 4,
            "grade": grade}


ROWS = [row("j0", "a", 2, "I use python daily."), row("j1", "b", 0, "I cook <b>soup</b> with python.")]


def built():
    corpus = {r["resume_id"]: r["resume_text"] for r in ROWS}
    return examples(ROWS, create_app(corpus, BM25(list(corpus.values())), Overlap()), ["j0"])


def test_every_result_carries_the_skills_and_years_it_was_built_with():
    results = built()[0]["results"]
    assert {r["id"]: (r["has"], r["years"]) for r in results} == {"a": (1, 4), "b": (1, 4)}
    assert "has 1 of 2 required skills, 4 years" in page(built())


def test_the_page_says_what_it_is_and_escapes_resume_text():
    html = page(built())
    assert "Synthetic" in html and "precomputed" in html
    assert "<b>soup</b>" not in html and "&lt;b&gt;soup&lt;/b&gt;" in html
    assert "We need python." in html
