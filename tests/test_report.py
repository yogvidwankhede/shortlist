from shortlist.report import render

RESULTS = {
    "ranking": {"sets": {"real_jobs_judge_labels": {
        "rankers": {"bm25": {"ndcg": [0.512, 0.48, 0.55], "jobs": 120}}, "mrr": {"bm25": 0.7},
        "steps": [{"old": "bm25", "new": "dense", "diff": [0.031, 0.01, 0.05], "mde": 0.02, "exceeds": True}]}},
        "retrieval": {"bm25": {"recall": [0.4, 0.3, 0.5], "unjudged": 0.0, "jobs": 100}}, "corpus": 2000,
        "train_pairs": 10, "test_pairs": 20, "second_judge": {}, "ungraded": {"m/test": 3},
        "provenance": {"commit": "abc1234", "data_sha256": "ff", "ollama": {"q": "d1"}}},
}


def test_the_report_states_the_numbers_it_was_given():
    text = render(RESULTS)
    assert "0.512 [0.480, 0.550]" in text
    assert "bm25 → dense" in text and "+0.031 [+0.010, +0.050]" in text
    assert "no human labels" in text.lower()


def test_missing_stages_are_said_to_be_missing():
    assert "Not run" in render({})


def test_judge_only_steps_are_not_called_shipping():
    text = render(RESULTS)
    assert "Ships" not in text and "None is a release decision" in text
    assert "abc1234" in text and "3 pairs" in text


def test_human_labels_are_reported_with_how_they_were_made():
    text = render({**RESULTS, "human": {"note": "Graded by a group; graders not recorded."}})
    assert "Graded by a group; graders not recorded." in text
    assert "no human labels" not in text.lower()
