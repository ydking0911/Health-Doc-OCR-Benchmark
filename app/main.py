from __future__ import annotations

import os
import subprocess
import time

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.providers import DotsOcrProvider, GlmOcrProvider, OcrProvider, PaddleOcrProvider
from app.schemas import OcrResult


PROVIDERS: dict[str, type[OcrProvider]] = {
    "paddleocr": PaddleOcrProvider,
    "glm_ocr": GlmOcrProvider,
    "dots_ocr": DotsOcrProvider,
}

app = FastAPI(title="Health Document OCR Benchmark", version="0.1.0")


def get_provider(name: str) -> OcrProvider:
    provider_cls = PROVIDERS.get(name)
    if provider_cls is None:
        raise HTTPException(status_code=400, detail=f"Unknown OCR provider: {name}")
    return provider_cls()


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ocr", response_model=OcrResult)
async def ocr(file: UploadFile = File(...), provider: str | None = None) -> OcrResult:
    provider_name = provider or os.getenv("OCR_PROVIDER", "paddleocr")
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image upload")

    started = time.perf_counter()
    extractor = get_provider(provider_name)
    result = extractor.extract(image_bytes)
    result.meta.latency_ms = int((time.perf_counter() - started) * 1000)
    result.meta.gpu_vram_mb = read_gpu_vram_mb()
    return result


def read_gpu_vram_mb() -> int | None:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    first = output.strip().splitlines()[0] if output.strip() else ""
    return int(first) if first.isdigit() else None
