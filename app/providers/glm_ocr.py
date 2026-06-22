from __future__ import annotations

import os
from typing import Any

from app.providers.base import OcrProvider
from app.providers.common import parse_health_fields, parse_json_fields
from app.schemas import OcrMeta, OcrResult, RawExtraction


EXTRACTION_PROMPT = """\
이 이미지는 한국 국가 일반건강검진 결과통보서입니다.
표에서 다음 검사 항목의 수치를 정확히 읽어 JSON으로만 출력하세요.
항목이 없거나 읽을 수 없으면 null로 표시하세요. JSON 외 다른 텍스트는 출력하지 마세요.

{
  "fasting_glucose": <공복혈당 mg/dL, 숫자만>,
  "systolic_bp": <수축기혈압 mmHg, 숫자만>,
  "diastolic_bp": <이완기혈압 mmHg, 숫자만>,
  "bmi": <체질량지수 kg/m2, 숫자만>,
  "hemoglobin": <혈색소 g/dL, 숫자만>,
  "ast": <AST U/L, 숫자만>,
  "alt": <ALT U/L, 숫자만>,
  "gamma_gtp": <γ-GTP U/L, 숫자만>,
  "creatinine": <크레아티닌 mg/dL, 숫자만>,
  "egfr": <e-GFR mL/min/1.73m2, 숫자만>
}"""


class GlmOcrProvider(OcrProvider):
    """VLM-based OCR provider for Korean health checkup documents.

    Defaults to Qwen2-VL-2B-Instruct; override with GLM_OCR_MODEL env var.
    Model must accept (image, text) input and return JSON-formatted text.
    """

    name = "glm_ocr"

    def __init__(self) -> None:
        self._model: Any | None = None
        self._processor: Any | None = None
        self.model_name = os.getenv("GLM_OCR_MODEL", "Qwen/Qwen2-VL-2B-Instruct")
        self.model_version = self.model_name

    def _load(self) -> tuple[Any, Any]:
        if self._model is None:
            try:
                import torch
                from transformers import AutoModelForImageTextToText, AutoProcessor
            except ImportError as exc:
                raise RuntimeError(
                    "transformers is not installed. "
                    "Install setup/requirements-glm-ocr.txt in the VLM environment."
                ) from exc

            device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
            self._processor = AutoProcessor.from_pretrained(
                self.model_name, trust_remote_code=True
            )
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.model_name,
                torch_dtype=__import__("torch").bfloat16 if device == "cuda" else __import__("torch").float32,
                device_map=device,
                trust_remote_code=True,
            )
        return self._model, self._processor

    def extract(self, image_bytes: bytes) -> OcrResult:
        import io

        from PIL import Image

        model, processor = self._load()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": EXTRACTION_PROMPT},
                ],
            }
        ]

        text_input = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[text_input], images=[image], return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        import torch

        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=300, do_sample=False)

        generated = processor.decode(
            output_ids[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()

        normalized_fields = parse_json_fields(generated)
        if not any(f.value is not None for f in normalized_fields.values()):
            normalized_fields = parse_health_fields(generated)

        return OcrResult(
            normalized_fields=normalized_fields,
            raw=RawExtraction(text=generated, regions=[]),
            meta=OcrMeta(provider=self.name, model_version=self.model_version),
        )


