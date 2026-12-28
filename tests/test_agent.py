import json

import pytest

from shortlist.agent import BudgetExceeded, build_agent, run, supports

CORPUS = {"a": "Skills used daily: python, sql.", "b": "Registered nurse.", "c": "I work with python."}


class ByTopic:
    """Answers each step from the prompt it is given."""

    def __init__(self, quote_for_sql="python, sql"):
        self.quote_for_sql = quote_for_sql

    def __call__(self, model, system, user, schema):
        if "requirements of the job" in system:
            return json.dumps({"skills": ["python", "sql"], "min_years": 3})
        if "outreach" in system:
            return json.dumps({"message": "Hello, would you like to talk?"})
        has = "python, sql" in user
        python = "python" in user.split("<resume>")[1]
        return json.dumps({"requirements": [
            {"skill": "python", "met": python, "quote": "python" if python else ""},
            {"skill": "sql", "met": has, "quote": self.quote_for_sql if has else ""}]})


def _search(job, k):
    return list(CORPUS)[:k]


def test_the_agent_ranks_by_grounded_requirements_and_only_drafts():
    result = run(build_agent("m", ByTopic(), _search, CORPUS), "python and sql engineer")
    assert [c["id"] for c in result["shortlist"]] == ["a", "c", "b"]
    assert result["shortlist"][0]["met"] == ["python", "sql"]
    assert result["draft"] == {"to": "a", "message": "Hello, would you like to talk?", "sent": False}
    assert [s["step"] for s in result["trace"]] == ["parse", "search", "screen", "draft"]


def test_a_claim_whose_quote_is_not_in_the_resume_is_rejected():
    result = run(build_agent("m", ByTopic("ten years of sql"), _search, CORPUS), "job")
    assert result["shortlist"][0]["met"] == ["python"]
    assert result["ungrounded"] == 1


def test_the_call_budget_stops_the_run():
    with pytest.raises(BudgetExceeded):
        run(build_agent("m", ByTopic(), _search, CORPUS, max_calls=2), "job")


def test_an_unreadable_screening_reply_counts_against_nobody_silently():
    def chat(model, system, user, schema):
        return json.dumps({"skills": ["python"], "min_years": 1}) if "requirements of the job" in system \
            else "not json"

    result = run(build_agent("m", chat, _search, CORPUS), "job")
    assert result["invalid"] >= 3 and result["draft"] is None


@pytest.mark.parametrize("quote", ["e", "<x>", "I have no experience with python", "ten years"])
def test_weak_or_negated_quotes_are_not_evidence(quote):
    assert not supports(quote, "python", "Nurse. I have no experience with python. ten years on wards.")


def test_a_quote_naming_the_skill_is_evidence():
    assert supports("built services in Python", "python", "I built services in Python for a bank.")
