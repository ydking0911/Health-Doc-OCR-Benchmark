from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_dots_ocr_provider_uses_transformers_inference():
    source = (ROOT / "app" / "providers" / "dots_ocr.py").read_text(encoding="utf-8")

    assert 'self.model_name = os.getenv("DOTS_OCR_MODEL", "rednote-hilab/dots.ocr")' in source
    assert "AutoModelForCausalLM.from_pretrained" in source
    assert "process_vision_info" in source
    assert '"status": "todo"' not in source


def test_dots_ocr_provider_builds_generation_inputs_directly():
    source = (ROOT / "app" / "providers" / "dots_ocr.py").read_text(encoding="utf-8")

    assert '"input_ids": input_ids' in source
    assert '"pixel_values": pixel_values.to(device=device, dtype=model.dtype)' in source
    assert '"image_grid_thw": grid_thw.to(device)' in source


def test_dots_ocr_provider_patches_missing_cache_position():
    source = (ROOT / "app" / "providers" / "dots_ocr.py").read_text(encoding="utf-8")

    assert "def _patch_dots_cache_position" in source
    assert "cache_position is None" in source


def test_dots_ocr_provider_injects_image_tokens_directly():
    source = (ROOT / "app" / "providers" / "dots_ocr.py").read_text(encoding="utf-8")

    assert "n_img_tokens" in source
    assert "image_token_id" in source
    assert 'convert_tokens_to_ids("<|imgpad|>")' in source
    assert "processor.image_processor" in source
    assert "input_ids == image_token_id" in source


def test_dots_ocr_requirements_install_qwen_vl_utils():
    requirements = (ROOT / "setup" / "requirements-dots-ocr.txt").read_text(encoding="utf-8")

    assert "qwen-vl-utils" in requirements
