from __future__ import annotations

import os
import re
import tempfile
from html.parser import HTMLParser
from typing import Any

from app.providers.base import OcrProvider
from app.providers.common import FIELD_UNITS, normalize_text_regions, parse_health_fields
from app.schemas import HEALTH_FIELD_LABELS, NormalizedField, OcrMeta, OcrResult, RawExtraction, RawRegion


_TABLE_LABEL_MAP: dict[str, str] = {
    "공복혈당": "fasting_glucose",
    "혈당": "fasting_glucose",
    "수축기혈압": "systolic_bp",
    "이완기혈압": "diastolic_bp",
    "체질량지수": "bmi",
    "bmi": "bmi",
    "혈색소": "hemoglobin",
    "hemoglobin": "hemoglobin",
    "ast": "ast",
    "sgot": "ast",
    "alt": "alt",
    "sgpt": "alt",
    "감마지티피": "gamma_gtp",
    "γ-gtp": "gamma_gtp",
    "크레아티닌": "creatinine",
    "creatinine": "creatinine",
    "사구체여과율": "egfr",
    "egfr": "egfr",
    "gfr": "egfr",
}


class _TableHtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] = []
        self._cell = ""
        self._in_cell = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell = ""
            self._in_cell = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "tr":
            if self._row:
                self.rows.append(self._row)
        elif tag in ("td", "th"):
            self._row.append(self._cell.strip())
            self._in_cell = False

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell += data


def _fields_from_table_html(html: str) -> dict[str, NormalizedField]:
    parser = _TableHtmlParser()
    parser.feed(html)
    fields: dict[str, NormalizedField] = {l: NormalizedField() for l in HEALTH_FIELD_LABELS}
    for row in parser.rows:
        if len(row) < 2:
            continue
        label_text = row[0].lower()
        canonical = next((v for k, v in _TABLE_LABEL_MAP.items() if k in label_text), None)
        if canonical is None:
            continue
        m = re.search(r"(\d+(?:\.\d+)?)", row[1])
        if m:
            try:
                fields[canonical] = NormalizedField(
                    value=float(m.group(1)),
                    unit=FIELD_UNITS.get(canonical),
                    confidence=0.9,
                    source_text=row[1].strip(),
                )
            except (TypeError, ValueError):
                pass
    return fields


class PaddleOcrProvider(OcrProvider):
    """PPStructure (lang='ch') for table detection + PaddleOCR (lang='korean') for flat-text fallback.

    PPStructure layout model only supports 'en' / 'ch'.  We use 'ch' because it is
    trained on dense Asian document layouts similar to Korean health-checkup tables.
    A separate Korean PaddleOCR instance provides accurate hangul text for regex
    fallback on fields that the table parser misses.
    """

    name = "paddleocr"

    def __init__(self) -> None:
        self._structure: Any | None = None   # PPStructure(lang='ch')
        self._korean: Any | None = None      # PaddleOCR(lang='korean')
        self.model_version = os.getenv("PADDLEOCR_MODEL_VERSION", "PP-StructureV2/PaddleOCR")

    def _get_structure(self) -> Any:
        if self._structure is None:
            try:
                from paddleocr import PPStructure
            except ImportError as exc:
                raise RuntimeError(
                    "PaddleOCR is not installed. "
                    "Install setup/requirements-paddleocr.txt in the paddle environment."
                ) from exc
            use_gpu = os.getenv("PADDLEOCR_USE_GPU", "true").lower() != "false"
            # 'ch' is required — PPStructure layout model only accepts 'en' or 'ch'.
            # Chinese layout model handles dense Asian table structures well.
            self._structure = PPStructure(
                table=True,
                ocr=True,
                lang="ch",
                use_gpu=use_gpu,
            )
        return self._structure

    def _get_korean_ocr(self) -> Any:
        if self._korean is None:
            try:
                from paddleocr import PaddleOCR
            except ImportError as exc:
                raise RuntimeError("PaddleOCR is not installed.") from exc
            use_gpu = os.getenv("PADDLEOCR_USE_GPU", "true").lower() != "false"
            self._korean = PaddleOCR(
                use_angle_cls=True,
                lang="korean",
                use_gpu=use_gpu,
            )
        return self._korean

    def extract(self, image_bytes: bytes) -> OcrResult:
        suffix = os.getenv("OCR_IMAGE_SUFFIX", ".png")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name

        try:
            # ── 1. PPStructure: table region detection + cell HTML ──────────
            structure_result = self._get_structure()(tmp_path)

            html_tables: list[str] = []
            structure_texts: list[str] = []
            regions: list[RawRegion] = []

            for region in structure_result or []:
                bbox = region.get("bbox")
                flat_bbox = [float(v) for v in bbox] if bbox else None
                if region.get("type") == "table":
                    table_res = region.get("res") or {}
                    html = table_res.get("html", "") if isinstance(table_res, dict) else ""
                    if html:
                        html_tables.append(html)
                    regions.append(RawRegion(text=f"[TABLE]\n{html}", bbox=flat_bbox))
                else:
                    for line in region.get("res") or []:
                        if not isinstance(line, (list, tuple)) or len(line) < 2:
                            continue
                        payload = line[1]
                        text = payload[0] if isinstance(payload, (list, tuple)) else str(payload)
                        conf = float(payload[1]) if isinstance(payload, (list, tuple)) and len(payload) > 1 else None
                        structure_texts.append(text)
                        regions.append(RawRegion(text=text, bbox=flat_bbox, confidence=conf))

            # ── 2. Korean PaddleOCR: flat text for hangul regex fallback ────
            korean_texts: list[str] = []
            korean_result = self._get_korean_ocr().ocr(tmp_path, cls=True)
            for page in korean_result or []:
                for line in page or []:
                    payload = line[1] if len(line) > 1 else ("", None)
                    text = payload[0] if payload else ""
                    if text:
                        korean_texts.append(text)

        finally:
            os.unlink(tmp_path)

        korean_flat = normalize_text_regions(korean_texts)
        raw_text = "\n".join(html_tables) + ("\n" + korean_flat if korean_flat else "")

        # ── Primary: table HTML (cell structure preserved) ──────────────────
        normalized_fields: dict[str, NormalizedField] = {l: NormalizedField() for l in HEALTH_FIELD_LABELS}
        for html in html_tables:
            for label, field in _fields_from_table_html(html).items():
                if field.value is not None and normalized_fields[label].value is None:
                    normalized_fields[label] = field

        # ── Fallback: Korean regex on Korean OCR flat text ──────────────────
        if korean_flat:
            regex_fields = parse_health_fields(korean_flat)
            for label, field in regex_fields.items():
                if normalized_fields[label].value is None and field.value is not None:
                    normalized_fields[label] = field

        return OcrResult(
            normalized_fields=normalized_fields,
            raw=RawExtraction(text=raw_text, regions=regions),
            meta=OcrMeta(provider=self.name, model_version=self.model_version),
        )
