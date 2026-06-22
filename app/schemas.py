from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


HEALTH_FIELD_LABELS = [
    "fasting_glucose",
    "systolic_bp",
    "diastolic_bp",
    "bmi",
    "hemoglobin",
    "ast",
    "alt",
    "gamma_gtp",
    "creatinine",
    "egfr",
]


class NormalizedField(BaseModel):
    value: float | str | None = None
    unit: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source_text: str | None = None


class RawRegion(BaseModel):
    text: str
    bbox: list[float] | None = None
    confidence: float | None = None
    page: int = 1


class RawExtraction(BaseModel):
    text: str = ""
    regions: list[RawRegion] = Field(default_factory=list)
    provider_payload: dict[str, Any] = Field(default_factory=dict)


class OcrMeta(BaseModel):
    provider: str
    latency_ms: int | None = None
    gpu_vram_mb: int | None = None
    model_version: str | None = None


class OcrResult(BaseModel):
    normalized_fields: dict[str, NormalizedField]
    raw: RawExtraction = Field(default_factory=RawExtraction)
    meta: OcrMeta

    @classmethod
    def empty(cls, provider: str, raw_text: str = "") -> "OcrResult":
        return cls(
            normalized_fields={label: NormalizedField() for label in HEALTH_FIELD_LABELS},
            raw=RawExtraction(text=raw_text, regions=[]),
            meta=OcrMeta(provider=provider),
        )
