"""Turn a cleared source (JSONL file, or a directory of parquet files) into a Corpus."""
import json
from collections.abc import Iterator
from pathlib import Path

from shortlist.schema import Corpus, Doc, Pair
from shortlist.sources import Source, require_cleared


def read_jsonl(path: Path) -> list[dict]:
    """One row per "\\n". str.splitlines would also split on U+2028 and friends inside CV text."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _rows(path: Path) -> Iterator[dict]:
    if path.is_dir():
        import pyarrow.parquet as pq

        files = sorted(path.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no parquet files in {path}")
        for f in files:
            for batch in pq.ParquetFile(f).iter_batches():
                yield from batch.to_pylist()
    else:
        with path.open() as f:
            yield from (json.loads(line) for line in f if line.strip())


def _grade(value, grade_map: dict | None, row: int) -> int | None:
    if value is None:
        return None
    grade = grade_map.get(value) if grade_map else value
    if not isinstance(grade, int) or not 0 <= grade <= 3:
        raise ValueError(f"row {row}: grade {value!r} is not in 0..3")
    return grade


def load(source: Source) -> Corpus:
    require_cleared(source)
    cols = source.columns
    docs: dict[str, Doc] = {}
    pairs: list[Pair] = []
    for n, row in enumerate(_rows(Path(source.path)), start=1):
        ids = {}
        for kind in ("job", "resume"):
            if f"{kind}_id" not in cols:
                continue
            doc_id = f"{source.name}:{row[cols[f'{kind}_id']]}"
            ids[kind] = doc_id
            docs[doc_id] = Doc(id=doc_id, source=source.name, kind=kind,
                               text=row[cols[f"{kind}_text"]] or "")
        if len(ids) == 2:
            value = row[cols["grade"]] if "grade" in cols else None
            pairs.append(Pair(job_id=ids["job"], resume_id=ids["resume"],
                              grade=_grade(value, source.grade_map, n)))
    return Corpus(docs=list(docs.values()), pairs=pairs)
