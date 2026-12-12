from collections import defaultdict

from pydantic import BaseModel


class TfSummary(BaseModel):
    tf: int = 0


class IdfSummary(BaseModel):
    idf: float= 0


class CSIndex(BaseModel):
    metadata: dict[str, dict[str, TfSummary | IdfSummary]] = {}
    total_docs: int = 0
