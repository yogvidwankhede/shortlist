import pytest

from shortlist.experiments import check_replies, evaluate, human_groups, recall_report, score_agent_run
from shortlist.load import read_jsonl
from shortlist.rankers import CrossEncoder
from shortlist.synth import write

GROUPS = {"j1": ("python", ["a", "b"], ["java", "python"], [0, 3]),
          "j2": ("java", ["c", "d"], ["java", "python"], [2, 0]),
          "j3": ("go", ["e", "f"], ["x", "y"], [0, 0])}
overlap = CrossEncoder(lambda pairs: [float(j in r) for j, r in pairs])


def test_evaluate_skips_jobs_with_nothing_relevant():
    assert evaluate(overlap, GROUPS) == {"j1": 1.0, "j2": 1.0}


def test_recall_counts_unjudged_results():
    out = recall_report(overlap, {"j1": "python"}, {"j1": {"b"}}, {"j1": {"a", "b"}},
                        ["a", "b", "z"], ["java", "python", "python"], k=2)
    assert out["recall"][0] == 1.0
    assert out["unjudged"] == pytest.approx(0.5)


def test_agent_scoring_uses_the_known_truth():
    result = {"parsed_skills": ["python", "sql"],
              "shortlist": [{"id": "a", "met": ["python", "sql"]}, {"id": "b", "met": ["python"]}]}
    score = score_agent_run(result, ["python", "sql"], {"a": ["python", "go"], "b": ["python"]})
    assert score == {"parse_recall": 1.0, "parse_precision": 1.0, "screen_correct": 3, "screen_total": 4,
                     "top_pick_right": True}


def test_agent_scoring_ignores_letter_case():
    result = {"parsed_skills": ["python", "bm25"], "shortlist": [{"id": "a", "met": ["python", "bm25"]}]}
    score = score_agent_run(result, ["Python", "BM25"], {"a": ["Python", "BM25"]})
    assert score["parse_recall"] == score["parse_precision"] == 1.0
    assert score["screen_correct"] == score["screen_total"] == 2 and score["top_pick_right"]


def test_a_run_where_nobody_meets_anything_has_no_pick():
    result = {"parsed_skills": ["python"], "shortlist": [{"id": "a", "met": []}]}
    assert not score_agent_run(result, ["python"], {"a": []})["top_pick_right"]


def test_an_oracle_agent_scores_perfectly_on_real_synthetic_rows(tmp_path):
    write(tmp_path / "s.jsonl", n_jobs=5)
    for row in read_jsonl(tmp_path / "s.jsonl"):
        if row["grade"] == 3:
            met = [s.lower() for s in row["job_skills"]]
            result = {"parsed_skills": met, "shortlist": [{"id": row["resume_id"], "met": met}]}
            score = score_agent_run(result, row["job_skills"], {row["resume_id"]: row["resume_skills"]})
            assert score["screen_correct"] == score["screen_total"] and score["top_pick_right"]


def test_human_grades_count_only_when_the_whole_pool_of_a_job_is_graded(tmp_path):
    (tmp_path / "jobs-me.jsonl").write_text('{"job_id": "j1", "resume_id": "a", "grade": 3}\n'
                                            '{"job_id": "j1", "resume_id": "b", "grade": 0}\n'
                                            '{"job_id": "j2", "resume_id": "c", "grade": 1}\n')
    out = human_groups(GROUPS, tmp_path)
    assert list(out) == ["j1"] and out["j1"][3] == [3, 0]


def test_a_job_with_nothing_relevant_contributes_no_difference_to_certificates():
    assert evaluate(overlap, GROUPS, empty=0.0)["j3"] == 0.0


def test_an_agent_run_with_mostly_unreadable_replies_is_not_saved():
    with pytest.raises(RuntimeError, match="unreadable"):
        check_replies(invalid=150, runs=30)
    check_replies(invalid=2, runs=30)
