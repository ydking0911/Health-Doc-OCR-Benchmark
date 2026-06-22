from __future__ import annotations

from abc import ABC, abstractmethod

from app.schemas import OcrResult


class OcrProvider(ABC):
    name: str

    @abstractmethod
    def extract(self, image_bytes: bytes) -> OcrResult:
        """Extract normalized health fields plus raw text/regions from image bytes."""
