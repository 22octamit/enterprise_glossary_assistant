# models.py
from pydantic import BaseModel, Field
from typing import List, Optional

EMBEDDING_CHOICES = [
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-base-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2",
]

class ColumnTask(BaseModel):
    schema_or_app: str = Field(..., alias="SCHEMA")
    table: str = Field(..., alias="TABLE_NAME")
    column: str = Field(..., alias="COLUMN_NAME")

class TermJSON(BaseModel):
    term: str
    definition: str
    synonyms: List[str]
    sources: List[str]
    confidence: float

class GenResult(BaseModel):
    input: ColumnTask
    topk_context: List[str]
    citations: List[str]
    output: TermJSON
