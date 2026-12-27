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
    assert counts == {"empty": 1, "non_english": 1, "orphan_pairs": 2}


def test_long_text_is_not_truncated():
    text = ("Python engineer building search systems. " * 1300)[:50_000].strip()
    out, _ = clean(Corpus(docs=[_doc("r", "resume", text)], pairs=[]))
    assert out.docs[0].text == text


def test_short_english_skill_list_is_kept():
    out, _ = clean(Corpus(docs=[_doc("r", "resume", "Python, SQL, AWS, Docker")], pairs=[]))
    assert len(out.docs) == 1
