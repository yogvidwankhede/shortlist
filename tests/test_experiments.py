import pytest

from shortlist.experiments import evaluate, recall_report, score_agent_run
from shortlist.rankers import CrossEncoder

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
