"""Registry of data sources. Nothing is loaded without a recorded licence and provenance check."""
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel


class UnclearedSource(Exception):
    pass


class Source(BaseModel):
    name: str
    url: str
    revision: str
    licence: str
    checked_on: date | None
    provenance: str
    path: str
    columns: dict[str, str]
    grade_map: dict[str, int] | None = None
    sample: int | None = None
    generator: str | None = None
    generator_jobs: int = 300


def load_registry(path: Path) -> dict[str, Source]:
    rows = yaml.safe_load(Path(path).read_text())["sources"] or []
    return {row["name"]: Source(**row) for row in rows}


def require_cleared(source: Source) -> None:
    if not (source.licence.strip() and source.checked_on and source.provenance.strip()):
        raise UnclearedSource(f"{source.name}: licence, provenance and check date are all required")
