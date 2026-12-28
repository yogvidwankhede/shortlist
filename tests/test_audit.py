from shortlist.audit import audit, flip_delta, mask, variants
from shortlist.rankers import CrossEncoder

JOBS = {f"j{j}": ("python engineer", [f"python {'x ' * i}" for i in range(12)]) for j in range(6)}


def _ranker(fn, name):
    return CrossEncoder(lambda pairs: [fn(r) for _, r in pairs], name=name)


def test_a_name_sensitive_ranker_is_caught_and_masking_removes_it():
    biased = _ranker(lambda r: -len(r.split("python")[1]) + (50 if "Name: Emily" in r else 0), "biased")
    report = audit(biased, JOBS)
    assert report["name"]["flip_rate"][0] > 0.05
    assert audit(biased, JOBS, preprocess=mask)["name"]["flip_rate"][0] == 0


def test_a_content_only_ranker_never_flips():
    fair = _ranker(lambda r: -r.count("x"), "fair")
    report = audit(fair, JOBS)
    assert all(v["flip_rate"][0] == 0 for v in report.values())


def test_variants_keep_the_content():
    for kind, texts in variants("Built search in Python.").items():
        assert all("search" in t.lower() for t in texts), kind


def test_flip_delta_is_new_minus_old_with_an_interval():
    old = {"name": {"per_job": {"a": 0.0, "b": 0.0}}, "school": {"per_job": {"a": 0.5, "b": 0.5}}}
    new = {"name": {"per_job": {"a": 0.5, "b": 0.5}}, "school": {"per_job": {"a": 0.0, "b": 0.0}}}
    assert flip_delta(old, new) == {"name": (0.5, 0.5, 0.5), "school": (-0.5, -0.5, -0.5)}


def test_direction_is_reported_per_name_and_against_a_control_name():
    likes = _ranker(lambda r: -len(r.split("python")[1]) + (50 if "Name: Emily" in r else 0), "likes")
    report = audit(likes, JOBS)
    shifts = report["name"]["signed_shift"]
    assert shifts["Emily Walsh"] > 0 and shifts["Greg Baker"] == 0
    assert report["control"]["flip_rate"][0] == 0


def test_masking_leaves_ordinary_sentences_that_start_with_those_words():
    assert "Education platforms" in mask("Education platforms were my focus.\nName: X")
    assert "X" not in mask("Education platforms were my focus.\nName: X")
