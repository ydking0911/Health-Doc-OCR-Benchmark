# Korean Table Pipeline Benchmark Design

## Goal

Compare two Korean health-document table extraction pipelines under the same
dataset, labels, metrics, and report format:

1. PP-OCRv5 Korean text recognition combined with Microsoft Table Transformer
   structure recognition.
2. PP-StructureV3 table recognition configured with Korean OCR.

The benchmark must distinguish OCR recognition failures from table/parser
mapping failures and produce machine-readable results consumable by the
existing report generator.

## Notebook Isolation

Create two independent Colab notebooks:

- `colab/ocr_PP_OCRv5_Korean_TableTransformer.ipynb`
- `colab/ocr_PP_StructureV3_Korean.ipynb`

The notebooks remain separate because the first pipeline combines PaddleOCR
and PyTorch Transformers, while the second uses the PaddleOCR/PaddleX document
pipeline. Independent runtimes reduce dependency conflicts and make latency and
peak VRAM measurements attributable to one pipeline.

Each notebook must be runnable from a fresh Colab GPU runtime from top to
bottom. It must expose configuration cells for input paths, output directory,
and document limit without requiring source edits elsewhere.

## Shared Inputs

Both notebooks use the same label schema as `eval/schema.py` and accept the
same inputs:

- Ground truth: `sample_data/synthetic/labels.json` by default.
- Images: `sample_data/synthetic/` by default.
- Optional Google Drive or uploaded dataset paths through configuration values.

Documents without a readable image are recorded as failed documents rather
than silently skipped.

## Pipeline A: PP-OCRv5 Korean and Table Transformer

1. Run PP-OCRv5 mobile detection and `korean_PP-OCRv5_mobile_rec`.
2. Preserve recognized text, confidence, and quadrilateral coordinates.
3. Run `microsoft/table-transformer-structure-recognition` on detected table
   regions or the full page when no table region is available.
4. Convert detected rows, columns, headers, and spanning cells into a common
   cell representation.
5. Assign OCR regions to cells using geometric overlap and center-point
   fallback.
6. Normalize table rows into the health-field schema using shared aliases and
   value/unit validation.

The raw artifact includes OCR regions and the reconstructed table cells so a
developer can determine whether a missing value was absent from OCR or lost in
cell mapping.

## Pipeline B: PP-StructureV3 with Korean OCR

1. Initialize PP-StructureV3 with table recognition enabled and unnecessary
   formula and seal modules disabled.
2. Configure the general OCR sub-pipeline for Korean PP-OCRv5 recognition.
3. Preserve the pipeline's table HTML/Markdown, OCR regions, and model metadata.
4. Convert table output into the same common cell representation used by
   Pipeline A.
5. Normalize rows through the same field aliases and validation rules.

If the installed PaddleOCR version cannot pass the Korean recognition model
through the high-level PP-StructureV3 configuration, the notebook must replace
the table-cell text with output from an explicit Korean PP-OCRv5 pass while
retaining PP-StructureV3 geometry. It must record this fallback in model
metadata.

## Common Intermediate Contract

Each extracted cell contains:

- `page`
- `row_index`
- `column_index`
- `row_span`
- `column_span`
- `bbox`
- `text`
- `ocr_confidence`
- `structure_confidence`

Each normalized field contains the existing `value`, `unit`, `confidence`, and
`source_text` values plus diagnostic data in the raw result:

- `status`: `parsed`, `ocr_missing`, `cell_unmapped`, `ambiguous`, or `invalid`
- `candidate_cells`
- `parser_reason`

The API schema does not change as part of this benchmark. Notebook artifacts
may carry these diagnostics alongside the existing prediction structure.

## Output Contract

Each notebook writes to `results/<model_id>/`:

- `predictions.json`: per-document normalized fields and diagnostic artifacts.
- `metrics.csv`: one row per document.
- `summary.json`: aggregate metrics and runtime metadata.
- `raw/<document_id>.json`: OCR regions, table cells, and masked raw text.

The two model IDs are:

- `pp_ocrv5_korean_table_transformer`
- `pp_structurev3_korean`

Every `summary.json` contains:

- `model`
- `documents`
- `successful_documents`
- `failed_documents`
- `field_accuracy`
- `missing_rate`
- `critical_error_rate`
- `table_cell_match_rate`
- `ocr_missing_rate`
- `parser_missing_rate`
- `avg_latency_ms`
- `p95_latency_ms`
- `max_vram_mb`
- `model_versions`
- `generated_at`

Rates are represented as values from 0 to 1. Latency includes inference and
post-processing but excludes one-time package installation and model download.
Peak VRAM is reset immediately before each document and synchronized before it
is sampled.

## Error Attribution

A ground-truth field is classified as:

- `ocr_missing` when neither its label nor expected value has a plausible OCR
  candidate.
- `cell_unmapped` when plausible OCR text exists but no reconstructed cell or
  normalized field receives it.
- `ambiguous` when multiple plausible measured-value cells cannot be resolved.
- `invalid` when a mapped value fails numeric, unit, or plausible-range checks.
- `parsed` when a valid normalized value is produced.

This attribution is diagnostic and does not replace the existing scoring
definitions in `eval/score.py`.

## Report Integration

Update `report/generate_report.py` to discover compatible `summary.json` files
under `results/` and add their aggregate rows to the existing comparison table.
Missing optional metrics render as `N/A`; malformed summaries produce a clear
warning and do not abort report generation for valid models.

The generated report adds a focused comparison section containing:

- Accuracy, missing, and critical-error metrics.
- OCR-missing versus parser-missing rates.
- Table-cell match rate.
- Average and p95 latency.
- Peak VRAM.
- A note that cross-model conclusions require more than the current single
  document.

## Privacy

Raw benchmark artifacts must not store unmasked personal or health identifiers.
Before writing artifacts, mask resident registration numbers, phone numbers,
email addresses, patient identifiers, and name fields where identifiable. The
original image is not copied into `results/`.

## Verification

Add repository tests that validate:

- Both notebooks are valid notebook JSON and contain the required model IDs,
  output filenames, metrics, masking step, and error-attribution statuses.
- Summary files are accepted by the report generator.
- Missing or malformed optional summaries do not break report generation.
- Existing scoring and notebook contract tests continue to pass.

Actual GPU accuracy, latency, and VRAM numbers remain unpopulated until each
notebook is executed. The notebooks must label unexecuted comparison values as
unavailable rather than inventing estimates.
