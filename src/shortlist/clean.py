"""Scrub contact details, then drop empty and non-English documents."""
import re

from py3langid.langid import MODEL_FILE, LanguageIdentifier

from shortlist.schema import Corpus, Doc

_LANG = LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"(?:https?://|www\.)\S+|\b(?:linkedin|github|gitlab|t)\.(?:com|me)/\S+", re.IGNORECASE)
_HANDLE = re.compile(r"(?<![\w@])@[A-Za-z_]\w{3,}")
_PHONE = re.compile(r"(?<![\w.])\+?\(?\d[\d ()-]{7,}\d(?![\w.])")


def _phone(match: re.Match) -> str:
    # Nine or more digits; "2019 - 2023" has eight and stays.
    return " " if sum(c.isdigit() for c in match.group()) >= 9 else match.group()


def scrub(text: str) -> str:
    for pattern in (_EMAIL, _URL, _HANDLE):
        text = pattern.sub(" ", text)
    return _PHONE.sub(_phone, text)


def _is_english(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    if sum(c.isascii() for c in letters) / len(letters) < 0.8:
        return False
    if len(letters) < 80:
        return True  # too short for a language model to judge; script check only
    lang, confidence = _LANG.classify(text[:5000])
    return lang == "en" or confidence < 0.9


def clean(corpus: Corpus) -> tuple[Corpus, dict[str, int]]:
    counts = {"empty": 0, "non_english": 0, "orphan_pairs": 0}
    kept: list[Doc] = []
    for doc in corpus.docs:
        text = scrub(doc.text).strip()
        if not text:
            counts["empty"] += 1
        elif not _is_english(text):
            counts["non_english"] += 1
        else:
            kept.append(doc.model_copy(update={"text": text}))
    ids = {d.id for d in kept}
    pairs = [p for p in corpus.pairs if p.job_id in ids and p.resume_id in ids]
    counts["orphan_pairs"] = len(corpus.pairs) - len(pairs)
    return Corpus(docs=kept, pairs=pairs), counts
