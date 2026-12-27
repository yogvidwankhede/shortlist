"""Scrub contact details, then drop empty and non-English documents."""
import re

from py3langid.langid import MODEL_FILE, LanguageIdentifier

from shortlist.schema import Corpus, Doc

_LANG = LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_SPELLED_EMAIL = re.compile(
    r"[\w.+-]+\s*[\[(]\s*at\s*[\])]\s*[\w-]+(?:\s*[\[(]\s*dot\s*[\])]\s*[\w-]+|\.[\w-]+)+", re.IGNORECASE)
_MESSENGER = re.compile(r"\b(?:skype|telegram|whatsapp|viber|discord)(?:[ \t]+id)?[ \t]*:[ \t]*\S+", re.IGNORECASE)
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_DOMAIN = re.compile(
    r"(?<![\w.-])(?:[\w-]+\.)+(?:com|me|io|net|org|dev|app|info|xyz|ru|ua|co|uk|de|pl)(?![\w.-]*\w)(?:/\S*)?",
    re.IGNORECASE)
_TECH_NAMES = {"asp.net", "ado.net", "vb.net", "ml.net", "socket.io", "java.io", "java.net", "system.io",
               "system.net", "draw.io",
               "webdriver.io", "cypress.io", "salesforce.com", "monday.com", "coursera.org", "scrum.org",
               "snov.io", "reply.io", "logz.io", "qase.io", "test.io", "utest.com", "hunter.io", "github.com",
               "stepic.org"}
_HANDLE = re.compile(r"(?<![\w@])@([A-Za-z_]\w{3,})")
_ANNOTATIONS = {"Component", "Autowired", "Override", "Test", "Service", "Repository", "Controller",
                "RestController", "Entity", "Bean", "Injectable", "Input", "Output", "NgModule", "Transactional",
                "SpringBootApplication", "RequestMapping", "Configuration", "Deprecated", "Before", "After"}
# 9 to 15 digits with up to two separator characters between neighbours.
_PHONE = re.compile(r"(?<![\w])\+?\(?\d(?:[ \t\n\u00a0\u2009\u202f().\-\u2010-\u2015/]{0,2}\d){8,14}(?!\w)")
# dd.mm.yyyy, mm.yyyy, yyyy.mm or a bare year, with . / - or space between the parts.
_DATE = re.compile(
    r"(?<!\d)(?:(?:(?:0?[1-9]|[12]\d|3[01])[./-])?(?:0?[1-9]|1[0-2])[ ./-](?:19|20)\d\d"
    r"|(?:19|20)\d\d(?:[./-](?:0[1-9]|1[0-2]))?)(?!\d)")
_THOUSANDS = re.compile(r"\d{1,3}(?:[ \u00a0,.]000){2,}")


def _digits(text: str) -> int:
    return sum(c.isdigit() for c in text)


def _phone(match: re.Match) -> str:
    found = match.group()
    # With the dates taken out, a date range keeps too few digits to be a phone number.
    dated = not found.startswith("+") and _DATE.search(found) and _digits(_DATE.sub(" ", found)) < 9
    if dated or _THOUSANDS.fullmatch(found):
        return found
    return " "


def _domain(match: re.Match) -> str:
    return match.group() if match.group().lower() in _TECH_NAMES else " "


def _handle(match: re.Match) -> str:
    return match.group() if match.group(1) in _ANNOTATIONS else " "


def scrub_counted(text: str) -> tuple[str, int]:
    removed = 0
    for pattern, replace in ((_SPELLED_EMAIL, " "), (_EMAIL, " "), (_MESSENGER, " "), (_URL, " "),
                             (_DOMAIN, _domain), (_HANDLE, _handle), (_PHONE, _phone)):
        def substitute(match: re.Match, replace=replace) -> str:
            nonlocal removed
            new = replace if isinstance(replace, str) else replace(match)
            removed += new != match.group()
            return new

        text = pattern.sub(substitute, text)
    return text, removed


def scrub(text: str) -> str:
    return scrub_counted(text)[0]


def _language(text: str) -> str:
    """"english", "other", "short_unchecked" (script check only) or "mixed_language" (kept, flagged)."""
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) / len(letters) < 0.8:
        return "other"
    if len(letters) < 80:
        return "short_unchecked"
    size = 2000
    starts = sorted({0, max(len(text) // 2 - size // 2, 0), max(len(text) - size, 0)})
    foreign = []
    for start in starts:
        lang, confidence = _LANG.classify(text[start:start + size])
        foreign.append(lang != "en" and confidence >= 0.9)
    if sum(foreign) > len(foreign) / 2:
        return "other"
    return "mixed_language" if any(foreign) else "english"


def clean(corpus: Corpus) -> tuple[Corpus, dict[str, int]]:
    counts = {"empty": 0, "non_english": 0, "orphan_pairs": 0, "scrubbed": 0, "short_unchecked": 0,
              "mixed_language": 0}
    kept: list[Doc] = []
    for doc in corpus.docs:
        text, removed = scrub_counted(doc.text)
        counts["scrubbed"] += removed
        text = text.strip()
        if not text:
            counts["empty"] += 1
        elif (language := _language(text)) == "other":
            counts["non_english"] += 1
        else:
            if language != "english":
                counts[language] += 1
            kept.append(doc.model_copy(update={"text": text}))
    ids = {d.id for d in kept}
    pairs = [p for p in corpus.pairs if p.job_id in ids and p.resume_id in ids]
    counts["orphan_pairs"] = len(corpus.pairs) - len(pairs)
    return Corpus(docs=kept, pairs=pairs), counts
