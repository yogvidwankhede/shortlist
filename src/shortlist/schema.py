from typing import Literal

from pydantic import BaseModel


class Doc(BaseModel):
    id: str
    source: str
    kind: Literal["job", "resume"]
    text: str


class Pair(BaseModel):
    job_id: str
    resume_id: str
    grade: int | None = None


class Corpus(BaseModel):
    docs: list[Doc]
    pairs: list[Pair]
