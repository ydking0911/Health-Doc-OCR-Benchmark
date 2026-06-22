# Korean Table Pipeline Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add two isolated Colab benchmarks for Korean table extraction and integrate their common summary metrics into the generated report.

**Architecture:** Each notebook owns its dependency installation and model inference but emits the same predictions, metrics, raw diagnostics, and summary schema. The report generator discovers JSON summaries independently of the existing CSV so notebook results can be copied into `results/` without rewriting aggregate files.

**Tech Stack:** Python, Jupyter/Colab, PaddleOCR, PaddleX PP-StructureV3, Hugging Face Transformers Table Transformer, PyTorch, pytest, matplotlib.

---

### Task 1: Define notebook and report contracts with tests

**Files:**
- Modify: `tests/test_colab_notebook.py`
- Create: `tests/test_report_generation.py`

- [ ] **Step 1: Add failing notebook contract tests**

Add notebook loaders and assertions for both new paths. Require model IDs, the four artifact names, common diagnostics, Korean model configuration, Table Transformer model name, PP-StructureV3 initialization, masking, latency, and VRAM measurement markers.

- [ ] **Step 2: Add failing report discovery tests**

Create temporary valid and malformed `summary.json` files. Assert `read_summary_jsons()` returns the valid model, warns for malformed files, formats optional metrics as `N/A`, and renders the Korean table pipeline comparison section.

- [ ] **Step 3: Run tests and confirm failure**

Run: `pytest tests/test_colab_notebook.py tests/test_report_generation.py -q`

Expected: failures for missing notebooks and missing report helper functions.

### Task 2: Add JSON summary discovery and comparison report

**Files:**
- Modify: `report/generate_report.py`
- Test: `tests/test_report_generation.py`

- [ ] **Step 1: Implement tolerant summary discovery**

Add `read_summary_jsons(results_dir: Path) -> list[dict[str, object]]`. Recursively discover `summary.json`, validate required model and core metric keys, warn and continue on invalid JSON or missing fields, and return deterministic model ordering.

- [ ] **Step 2: Merge discovered summaries in the CLI**

Add `--results-dir`, merge JSON rows over same-model CSV rows, and retain compatibility when the results directory does not exist.

- [ ] **Step 3: Render extended metrics**

Add a Korean table pipeline section with cell match, OCR missing, parser missing, p95 latency, and peak VRAM. Use `N/A` for absent values and keep the existing main table and chart functional.

- [ ] **Step 4: Run report tests**

Run: `pytest tests/test_report_generation.py -q`

Expected: all report tests pass.

### Task 3: Create PP-OCRv5 Korean plus Table Transformer notebook

**Files:**
- Create: `colab/ocr_PP_OCRv5_Korean_TableTransformer.ipynb`
- Test: `tests/test_colab_notebook.py`

- [ ] **Step 1: Add setup and configuration cells**

Install compatible PaddleOCR, PaddlePaddle, Transformers, and PyTorch packages. Define `MODEL_ID = "pp_ocrv5_korean_table_transformer"`, dataset paths, output paths, document limit, and `microsoft/table-transformer-structure-recognition`.

- [ ] **Step 2: Add common utilities**

Implement label loading, health-field aliases, PII masking, GPU synchronization/reset/sampling, scoring, p95 calculation, and JSON/CSV artifact writing.

- [ ] **Step 3: Add inference and table reconstruction**

Run `PP-OCRv5_mobile_det` with `korean_PP-OCRv5_mobile_rec`, preserve quadrilateral regions, detect rows/columns/headers/spans with Table Transformer, assign OCR regions to cells by center/overlap, and emit the common cell contract.

- [ ] **Step 4: Add normalization and diagnostics**

Map reconstructed rows to health fields and classify each expected field as `parsed`, `ocr_missing`, `cell_unmapped`, `ambiguous`, or `invalid`, preserving candidate cells and parser reasons.

- [ ] **Step 5: Add benchmark execution cell**

Write `predictions.json`, `metrics.csv`, `summary.json`, and masked `raw/<document_id>.json`; display per-document and aggregate metric tables.

### Task 4: Create PP-StructureV3 Korean notebook

**Files:**
- Create: `colab/ocr_PP_StructureV3_Korean.ipynb`
- Test: `tests/test_colab_notebook.py`

- [ ] **Step 1: Add isolated setup and configuration**

Install PaddleOCR/PaddleX dependencies and define `MODEL_ID = "pp_structurev3_korean"` with the same input/output configuration and metric contract.

- [ ] **Step 2: Configure the document pipeline**

Initialize `PPStructureV3` with table recognition enabled, Korean PP-OCRv5 recognition, and formula/seal recognition disabled. Record whether direct Korean configuration or explicit Korean OCR replacement is used.

- [ ] **Step 3: Normalize PP-Structure output**

Extract OCR regions and HTML/Markdown table results, convert rows/cells into the common cell contract, then run the same health-field normalization and error attribution semantics as the first notebook.

- [ ] **Step 4: Add benchmark execution and artifacts**

Measure synchronized per-document latency and peak VRAM, mask raw text, write all four common artifacts, and display the same per-document and aggregate metric tables.

### Task 5: Verify the complete repository

**Files:**
- Modify: `README.md`
- Test: `tests/test_colab_notebook.py`
- Test: `tests/test_report_generation.py`

- [ ] **Step 1: Document both benchmark commands**

Add the notebook names, model IDs, artifact locations, and report regeneration command to README without publishing estimated GPU values.

- [ ] **Step 2: Validate notebook JSON and contracts**

Run: `python -m json.tool colab/ocr_PP_OCRv5_Korean_TableTransformer.ipynb >/dev/null && python -m json.tool colab/ocr_PP_StructureV3_Korean.ipynb >/dev/null`

Expected: both commands exit successfully.

- [ ] **Step 3: Run focused tests**

Run: `pytest tests/test_colab_notebook.py tests/test_report_generation.py -q`

Expected: all focused tests pass.

- [ ] **Step 4: Run the full suite**

Run: `pytest -q`

Expected: all repository tests pass. GPU execution is explicitly reported as pending Colab execution.
