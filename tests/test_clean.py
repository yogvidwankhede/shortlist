import re

import pytest

from shortlist.clean import clean, scrub
from shortlist.schema import Corpus, Doc, Pair


def test_scrub_removes_contacts():
    out = scrub("Mail a.b@x.com, call +1 (555) 010-9999, see https://me.dev. Python 3.11")
    assert "a.b@x.com" not in out and "555" not in out and "me.dev" not in out
    assert "Python 3.11" in out


def test_scrub_removes_handles_and_profile_links_but_keeps_tech_names():
    out = scrub("Telegram @john_doe, linkedin.com/in/john-doe. ASP.NET, Node.js, 2019-2023")
    assert "john" not in out
    assert "ASP.NET" in out and "Node.js" in out and "2019-2023" in out


def _doc(i, kind, text):
    return Doc(id=i, source="s", kind=kind, text=text)


def test_empty_and_non_english_are_dropped_and_counted():
    corpus = Corpus(
        docs=[_doc("j", "job", "We are hiring a backend engineer to build search services."),
              _doc("blank", "resume", "   "),
              _doc("uk", "resume", "Досвідчений розробник програмного забезпечення, шукаю цікаву роботу в команді.")],
        pairs=[Pair(job_id="j", resume_id="blank"), Pair(job_id="j", resume_id="uk")])
    out, counts = clean(corpus)
    assert [d.id for d in out.docs] == ["j"] and out.pairs == []
    assert counts == {"empty": 1, "non_english": 1, "orphan_pairs": 2, "scrubbed": 0, "short_unchecked": 1,
                      "mixed_language": 0}


def test_long_text_is_not_truncated():
    text = ("Python engineer building search systems. " * 1300)[:50_000].strip()
    out, _ = clean(Corpus(docs=[_doc("r", "resume", text)], pairs=[]))
    assert out.docs[0].text == text


def test_short_english_skill_list_is_kept():
    out, _ = clean(Corpus(docs=[_doc("r", "resume", "Python, SQL, AWS, Docker")], pairs=[]))
    assert len(out.docs) == 1


@pytest.mark.parametrize("text", [
    "Call +1 555-010-9999.", "Phone +380671234567.", "555.010.9999", "067/123/4567",
    "+38\u00a0067\u00a0123\u00a045\u00a067", "067\u2013123\u201345\u201367", "+380 67\n123 45 67",
    "facebook.com/john.doe", "behance.net/johnd", "johndoe.github.io/cv", "me.dev",
    "telegram: john_doe", "Skype: live:john.doe", "john [at] gmail [dot] com",
])
def test_scrub_removes_every_reviewed_contact_format(text):
    assert not re.search(r"john|\d{3}|me\.dev", scrub(text))


@pytest.mark.parametrize("text", [
    "01 2019 - 05 2023", "2015-2018 2019-2023", "1 000 000 000 requests", "@Component @Autowired",
    "ASP.NET, Socket.IO, Node.js, java.io", "03.2020 - 11.2022",
])
def test_scrub_keeps_dates_numbers_and_tech_names(text):
    assert scrub(text) == text


def test_text_the_language_check_cannot_judge_is_counted():
    spanish = "Soy ingeniero de software con experiencia en sistemas de búsqueda y bases de datos. " * 3
    english = "I am a software engineer who builds search systems and maintains databases for teams. " * 90
    out, counts = clean(Corpus(docs=[_doc("short", "resume", "Python, SQL, AWS"),
                                     _doc("tail", "resume", english + spanish * 12)], pairs=[]))
    assert counts["short_unchecked"] == 1
    assert counts["mixed_language"] == 1
    assert {d.id for d in out.docs} == {"short", "tail"}


@pytest.mark.parametrize("text", [
    "01.02.2019-03.04.2021", "(01.02.2019-03.04", "2019.05-2021.08", "05.2019 (2.5 years)",
    "05.2019-07.2021 (2", "03/2018-04/2020 (2", "webdriver.io, cypress.io, salesforce.com, monday.com",
    "Viber:\n\n1) Support",
])
def test_scrub_keeps_real_world_date_shapes_and_tool_names(text):
    assert scrub(text) == text
