import json

from shortlist.static_demo import export, report_html


def row(resume, text):
    return {"job_id": "j0", "job_text": "A frontend role. We need python.", "job_skills": ["Python", "SQL"], "job_years": 3,
            "resume_id": resume, "resume_text": text, "resume_skills": ["Python"], "resume_years": 4, "grade": 2}


def test_export_writes_one_vector_and_the_ground_truth_per_resume(tmp_path):
    def encode(texts):
        return [[1.0, 0.0] for _ in texts]

    export(tmp_path, [row("a", "I use python."), row("b", "I cook.")], encode, {"ranking": {"x": 1}})
    corpus = json.loads((tmp_path / "corpus.json").read_text())
    assert [r["id"] for r in corpus["resumes"]] == ["a", "b"]
    assert corpus["resumes"][0]["skills"] == ["Python"] and corpus["resumes"][0]["years"] == 4
    assert corpus["dim"] == 2 and (tmp_path / "vectors.bin").stat().st_size == 2 * 2 * 4
    assert corpus["jobs"][0]["text"] == "A frontend role. We need python." and corpus["names"] and corpus["schools"]
    assert json.loads((tmp_path / "results.json").read_text()) == {"ranking": {"x": 1}}


def test_the_report_page_renders_headings_and_tables():
    html = report_html("# Title\n\n## Part\n\n| a | b |\n|---|---|\n| 1 | <script> |\n")
    assert '<h2 id="part">Part</h2>' in html and "<table>" in html
    assert "<script>" not in html.split("<main")[1]
