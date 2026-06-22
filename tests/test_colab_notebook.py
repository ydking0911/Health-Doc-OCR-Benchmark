import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "colab" / "ocr_benchmark.ipynb"
PADDLEOCR_VL_NOTEBOOK = ROOT / "colab" / "ocr_PaddleOCR_VL.ipynb"
PP_OCRV5_KOREAN_NOTEBOOK = ROOT / "colab" / "ocr_PP_OCRv5_Korean.ipynb"
TABLE_TRANSFORMER_NOTEBOOK = ROOT / "colab" / "ocr_PP_OCRv5_Korean_TableTransformer.ipynb"
PP_STRUCTUREV3_KOREAN_NOTEBOOK = ROOT / "colab" / "ocr_PP_StructureV3_Korean.ipynb"


def _cell_sources() -> list[str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(cell.get("source", "")) for cell in notebook["cells"]]


def _paddleocr_vl_cell_sources() -> list[str]:
    notebook = json.loads(PADDLEOCR_VL_NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(cell.get("source", "")) for cell in notebook["cells"]]


def _pp_ocrv5_korean_cell_sources() -> list[str]:
    notebook = json.loads(PP_OCRV5_KOREAN_NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(cell.get("source", "")) for cell in notebook["cells"]]


def _notebook_source(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join("".join(cell.get("source", "")) for cell in notebook["cells"])


def test_colab_defaults_to_uploaded_checkup_image():
    source = "\n".join(_cell_sources())

    assert 'DATA_SOURCE = "uploaded_image"' in source
    assert 'UPLOADED_IMAGE_PATH = Path("/content/일반건강검진.png")' in source
    assert 'document_id": "일반건강검진"' in source


def test_colab_report_is_written_directly_to_report_dir():
    source = "\n".join(_cell_sources())

    assert 'REPORT_DIR = Path("/content/report")' in source
    assert 'report_path = REPORT_DIR / "ocr-benchmark-report.md"' in source
    assert "from report.generate_report import main as generate_report_main" not in source


def test_colab_runs_dots_ocr_in_inline_benchmark_flow():
    source = "\n".join(_cell_sources())

    assert '"dots_ocr"' in source
    assert "class DotsOcrProvider(OcrProvider):" in source
    assert "from app.providers.dots_ocr import DotsOcrProvider" not in source


def test_colab_dots_ocr_uses_transformers_inference():
    source = "\n".join(_cell_sources())

    assert 'DOTS_OCR_MODEL = "rednote-hilab/dots.ocr"' in source
    assert "AutoModelForCausalLM.from_pretrained" in source
    assert "process_vision_info" in source
    assert '"status": "todo"' not in source
    assert 'inputs.pop("mm_token_type_ids", None)' in source
    assert "def _patch_dots_cache_position" in source
    assert "cache_position is None" in source


def test_colab_installs_transformers_without_shell_redirect():
    source = "\n".join(_cell_sources())

    assert '"transformers>=4.51.0"' in source
    assert "!pip install -q transformers>=4.47.0" not in source


def test_colab_report_includes_five_model_catalog():
    source = "\n".join(_cell_sources())

    for model in ["GLM-OCR", "PaddleOCR (PP-StructureV3)", "dots.ocr", "MinerU 2.5", "PaddleOCR-VL-1.5"]:
        assert model in source
    assert "model_catalog_md" in source


def test_colab_includes_mineru_and_paddleocr_vl_benchmark_providers():
    source = "\n".join(_cell_sources())

    assert '"mineru_2_5"' in source
    assert '"paddleocr_vl"' in source
    assert "class MinerUProvider(OcrProvider):" in source
    assert "class PaddleOcrVlProvider(OcrProvider):" in source
    assert 'cmd = ["mineru", "-p", tmp_path, "-o", out_dir]' in source
    assert "subprocess.run(cmd" in source
    assert 'PADDLEOCR_VL_MODEL = "PaddlePaddle/PaddleOCR-VL"' in source


def test_colab_includes_qwen_vl_raw_benchmarks():
    source = "\n".join(_cell_sources())

    assert '"qwen2_5_vl_3b"' in source
    assert '"qwen2_5_vl_7b"' in source
    assert 'QWEN2_5_VL_3B_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"' in source
    assert 'QWEN2_5_VL_7B_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"' in source
    assert "class QwenVlProvider(OcrProvider):" in source
    assert "qwen_insight_md" in source


def test_colab_data_prep_has_expected_fields_fallback():
    source = "\n".join(_cell_sources())

    assert "DEFAULT_EXPECTED_FIELDS = {" in source
    assert 'EXPECTED_FIELDS = globals().get("EXPECTED_FIELDS", DEFAULT_EXPECTED_FIELDS)' in source


def test_colab_upload_image_path_handles_korean_filename_normalization():
    source = "\n".join(_cell_sources())

    assert "import unicodedata" in source
    assert "def _find_uploaded_image" in source
    assert 'unicodedata.normalize("NFC", p.name)' in source


def test_colab_data_prep_refreshes_uploaded_image_path():
    source = "\n".join(_cell_sources())

    assert 'UPLOADED_IMAGE_PATH = _find_uploaded_image(Path(globals().get("UPLOADED_IMAGE_PATH", "/content/일반건강검진.png")))' in source
    assert 'print(f"✓ 사용 이미지: {UPLOADED_IMAGE_PATH}")' in source


def test_colab_benchmark_cells_validate_eval_data_before_running():
    source = "\n".join(_cell_sources())

    assert "def require_eval_data()" in source
    assert "§4 평가 데이터 준비 셀을 먼저 실행하세요." in source
    assert "labels_path=labels_path" in source
    assert "image_root=image_root" in source


def test_colab_glm_cell_uses_glm_provider():
    source = "\n".join(_cell_sources())

    assert 'if "glm_ocr" in MODELS_TO_RUN:' in source
    assert "glm_provider = GlmOcrProvider()" in source


def test_paddleocr_vl_dedicated_notebook_is_isolated():
    source = "\n".join(_paddleocr_vl_cell_sources())

    assert "PaddleOCR-VL 전용 벤치마크" in source
    assert "PaddleOCRVL" in source
    assert 'paddleocr[doc-parser]>=3.4.0' in source
    assert "paddlepaddle-gpu==3.2.1" in source
    assert "https://download.pytorch.org/whl/cpu" in source
    assert "CPU PyTorch" in source
    assert '_PADDLEOCR_VL_PROVIDER = globals().get("_PADDLEOCR_VL_PROVIDER")' in source
    assert "def get_paddleocr_vl_provider()" in source
    assert "provider = get_paddleocr_vl_provider()" in source
    assert "def parse_paddleocr_vl_fields" in source
    assert "class HtmlTableParser" in source
    assert '"normalized_fields": parse_paddleocr_vl_fields(raw_text)' in source
    assert "def rescore_saved_raw()" in source
    assert "paddleocr_vl_rescore_rows = rescore_saved_raw()" in source
    assert "paddleocr==2.9.1" not in source
    assert "DotsOcrProvider" not in source
    assert "QwenVlProvider" not in source
    assert 'MODEL_NAME = "paddleocr_vl"' in source


def test_pp_ocrv5_korean_dedicated_notebook_uses_korean_mobile_rec():
    source = "\n".join(_pp_ocrv5_korean_cell_sources())

    assert "PP-OCRv5 Korean mobile rec 전용 벤치마크" in source
    assert "from paddleocr import PaddleOCR" in source
    assert 'MODEL_NAME = "pp_ocrv5_korean_mobile_rec"' in source
    assert "https://download.pytorch.org/whl/cpu" in source
    assert "CPU PyTorch" in source
    assert '"--force-reinstall", "Pillow>=10.4.0"' in source
    assert "Pillow/PIL import 오류가 나면 설치 셀 실행 후 런타임 재시작" in source
    assert 'text_detection_model_name="PP-OCRv5_mobile_det"' in source
    assert 'text_recognition_model_name="korean_PP-OCRv5_mobile_rec"' in source
    assert "use_doc_orientation_classify=False" in source
    assert "use_doc_unwarping=False" in source
    assert "use_textline_orientation=False" in source
    assert "def flatten_paddleocr_result" in source
    assert "def parse_health_fields" in source
    assert "def parse_blood_pressure_measurement" in source
    assert "def parse_split_korean_health_rows" in source
    assert '("공복혈당", "혈당")' in source
    assert '("혈색소", "빈혈")' in source
    assert '("혈압최고최저", "최고최저"), 6' in source
    assert "def run_benchmark()" in source
    assert "pp_ocrv5_korean_rows = run_benchmark()" in source
    assert "def rescore_saved_raw()" in source
    assert "pp_ocrv5_korean_rescore_rows = rescore_saved_raw()" in source
    assert "PaddleOCRVL" not in source
    assert "paddleocr[doc-parser]" not in source


def test_table_transformer_notebook_has_common_benchmark_contract():
    source = _notebook_source(TABLE_TRANSFORMER_NOTEBOOK)

    assert 'MODEL_ID = "pp_ocrv5_korean_table_transformer"' in source
    assert 'TABLE_MODEL = "microsoft/table-transformer-structure-recognition"' in source
    assert 'text_recognition_model_name="korean_PP-OCRv5_mobile_rec"' in source
    assert "TableTransformerForObjectDetection" in source
    assert "assign_ocr_to_cells" in source
    assert "mask_sensitive_text" in source
    assert "torch.cuda.reset_peak_memory_stats" in source
    for artifact in ["predictions.json", "metrics.csv", "summary.json", "raw"]:
        assert artifact in source
    for metric in ["table_cell_match_rate", "ocr_missing_rate", "parser_missing_rate", "p95_latency_ms"]:
        assert metric in source
    for status in ["parsed", "ocr_missing", "cell_unmapped", "ambiguous", "invalid"]:
        assert status in source


def test_pp_structurev3_korean_notebook_has_common_benchmark_contract():
    source = _notebook_source(PP_STRUCTUREV3_KOREAN_NOTEBOOK)

    assert 'MODEL_ID = "pp_structurev3_korean"' in source
    assert "PPStructureV3" in source
    assert 'lang="korean"' in source
    assert "use_table_recognition=True" in source
    assert "use_formula_recognition=False" in source
    assert "use_seal_recognition=False" in source
    assert "mask_sensitive_text" in source
    assert "torch.cuda.reset_peak_memory_stats" in source
    for artifact in ["predictions.json", "metrics.csv", "summary.json", "raw"]:
        assert artifact in source
    for metric in ["table_cell_match_rate", "ocr_missing_rate", "parser_missing_rate", "p95_latency_ms"]:
        assert metric in source
    for status in ["parsed", "ocr_missing", "cell_unmapped", "ambiguous", "invalid"]:
        assert status in source


def test_new_table_notebooks_install_paddle_gpu_from_official_cuda_index():
    for path in [TABLE_TRANSFORMER_NOTEBOOK, PP_STRUCTUREV3_KOREAN_NOTEBOOK]:
        source = _notebook_source(path)
        assert "paddlepaddle-gpu==3.2.1" in source
        assert "https://www.paddlepaddle.org.cn/packages/stable/cu126/" in source
        assert "런타임을 다시 시작" in source
