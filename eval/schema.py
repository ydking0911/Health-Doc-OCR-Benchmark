from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field


class GroundTruthField(BaseModel):
    value: float | str | None
    unit: str | None = None
    confidence: float | None = None


class GroundTruthDocument(BaseModel):
    document_id: str
    image_path: str | None = None
    fields: dict[str, GroundTruthField] = Field(default_factory=dict)


class GroundTruthDataset(BaseModel):
    documents: list[GroundTruthDocument]


def load_ground_truth(path: str | Path) -> GroundTruthDataset:
    with Path(path).open("r", encoding="utf-8") as fp:
        payload = json.load(fp)
    if isinstance(payload, list):
        payload = {"documents": payload}
    return GroundTruthDataset(**payload)
