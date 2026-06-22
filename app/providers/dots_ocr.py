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


def _patch_dots_cache_position(model: Any) -> None:
    """Handle dots.ocr remote code with generation APIs that pass cache_position=None."""
    if getattr(model, "_dots_cache_position_patched", False):
        return

    original = model.prepare_inputs_for_generation

    def patched_prepare_inputs_for_generation(input_ids: Any, *args: Any, cache_position: Any = None, **kwargs: Any) -> Any:
        if cache_position is None:
            import torch

            cache_position = torch.arange(input_ids.shape[1], device=input_ids.device)
        return original(input_ids, *args, cache_position=cache_position, **kwargs)

    model.prepare_inputs_for_generation = patched_prepare_inputs_for_generation
    model._dots_cache_position_patched = True


class DotsOcrProvider(OcrProvider):
    """dots.ocr provider using Hugging Face Transformers inference."""

    name = "dots_ocr"

    def __init__(self) -> None:
        self._model: Any | None = None
        self._processor: Any | None = None
        self._process_vision_info: Any | None = None
        self.model_name = os.getenv("DOTS_OCR_MODEL", "rednote-hilab/dots.ocr")
        self.model_version = self.model_name

    def _load(self) -> tuple[Any, Any, Any]:
        if self._model is None:
            try:
                import torch
                from qwen_vl_utils import process_vision_info
                from transformers import AutoModelForCausalLM, AutoProcessor
            except ImportError as exc:
                raise RuntimeError(
                    "dots.ocr dependencies are not installed. "
                    "Missing package for `qwen_vl_utils` is `qwen-vl-utils`. "
                    "Install setup/requirements-dots-ocr.txt in the dots_ocr environment."
                ) from exc

            device = "cuda" if torch.cuda.is_available() else "cpu"
            load_kwargs: dict[str, Any] = {
                "torch_dtype": torch.bfloat16 if device == "cuda" else torch.float32,
                "trust_remote_code": True,
            }
            if device == "cuda":
                load_kwargs["device_map"] = "auto"
            attn = os.getenv("DOTS_OCR_ATTN", "sdpa")
            if attn:
                load_kwargs["attn_implementation"] = attn

            self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **load_kwargs)
            if device == "cpu":
                self._model = self._model.to(device)
            self._model.eval()
            _patch_dots_cache_position(self._model)
            self._processor = AutoProcessor.from_pretrained(
                self.model_name, trust_remote_code=True
            )
            self._process_vision_info = process_vision_info
        return self._model, self._processor, self._process_vision_info

    def extract(self, image_bytes: bytes) -> OcrResult:
        import io

        import torch
        from PIL import Image

        # Pass PIL image directly — file-path strings cause apply_chat_template
        # to skip image token placeholders, leaving img_mask all-zeros at inference.
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        model, processor, process_vision_info = self._load()

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": EXTRACTION_PROMPT},
                ],
            }
        ]
        image_inputs, video_inputs = process_vision_info(messages)

        # dots.ocr chat templates can leave <|imgpad|> unexpanded with some
        # transformers/remote-code combinations. Build input_ids explicitly so
        # the image token count matches the vision embeddings.
        vis = processor.image_processor(images=image_inputs, return_tensors="pt")
        pixel_values = vis["pixel_values"]
        grid_thw = vis["image_grid_thw"]
        merge = int(getattr(model.config.vision_config, "spatial_merge_size", 2))
        n_img_tokens = int((grid_thw.prod(dim=-1) // (merge * merge)).sum())

        tokenizer = processor.tokenizer
        image_token_id = tokenizer.convert_tokens_to_ids("<|imgpad|>")
        if image_token_id is None or image_token_id < 0:
            image_token_id = int(model.config.image_token_id)
        text_input = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        marker = "<|img|><|imgpad|><|endofimg|>"
        if marker in text_input:
            prefix, suffix = text_input.split(marker, 1)
            prefix_ids = tokenizer(prefix + "<|img|>", add_special_tokens=False)["input_ids"]
            suffix_ids = tokenizer("<|endofimg|>" + suffix, add_special_tokens=False)["input_ids"]
            ids = prefix_ids + [image_token_id] * n_img_tokens + suffix_ids
        else:
            base_ids = tokenizer(text_input, add_special_tokens=False)["input_ids"]
            ids = [image_token_id] * n_img_tokens + base_ids

        device = next(model.parameters()).device
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        inputs = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "pixel_values": pixel_values.to(device=device, dtype=model.dtype),
            "image_grid_thw": grid_thw.to(device),
        }
        assert int((input_ids == image_token_id).sum()) == n_img_tokens, "Image token injection failed"

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=int(os.getenv("DOTS_OCR_MAX_NEW_TOKENS", "512")),
                do_sample=False,
            )

        generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
        generated = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        normalized_fields = parse_json_fields(generated)
        if not any(field.value is not None for field in normalized_fields.values()):
            normalized_fields = parse_health_fields(generated)

        return OcrResult(
            normalized_fields=normalized_fields,
            raw=RawExtraction(
                text=generated,
                regions=[],
                provider_payload={"model": self.model_name},
            ),
            meta=OcrMeta(provider=self.name, model_version=self.model_version),
        )
