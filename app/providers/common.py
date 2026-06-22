from __future__ import annotations

import json
import re
from collections.abc import Iterable
from html.parser import HTMLParser
from typing import Any

from app.schemas import HEALTH_FIELD_LABELS, NormalizedField


FIELD_PATTERNS: dict[str, tuple[str, str | None, list[str]]] = {
    "fasting_glucose": (r"(?:공복\s*혈당|혈당|glucose)[^\d]{0,12}(\d+(?:\.\d+)?)", "mg/dL", []),
    "systolic_bp": (r"(?:혈압|blood\s*pressure)[^\d]{0,12}(\d{2,3})\s*/\s*(\d{2,3})", "mmHg", []),
    "diastolic_bp": (r"(?:이완기\s*혈압|이완기)[^\d]{0,12}(\d{2,3})", "mmHg", []),
    "bmi": (r"(?:BMI|체질량)[^\d]{0,12}(\d+(?:\.\d+)?)", "kg/m2", []),
    "hemoglobin": (r"(?:혈색소|hemoglobin)[^\d]{0,12}(\d+(?:\.\d+)?)", "g/dL", []),
    "ast": (r"(?:AST|SGOT)[^\d]{0,12}(\d+(?:\.\d+)?)", "U/L", []),
    "alt": (r"(?:ALT|SGPT)[^\d]{0,12}(\d+(?:\.\d+)?)", "U/L", []),
    "gamma_gtp": (r"(?:γ\s*-?\s*GTP|감마\s*지티피|GGT)[^\d]{0,12}(\d+(?:\.\d+)?)", "U/L", []),
    "creatinine": (r"(?:크레아티닌|creatinine)[^\d]{0,12}(\d+(?:\.\d+)?)", "mg/dL", []),
    "egfr": (r"(?:e-?GFR|사구체)[^\d]{0,12}(\d+(?:\.\d+)?)", "mL/min/1.73m2", []),
}

# Units per field — shared across all VLM providers
FIELD_UNITS: dict[str, str] = {
    "fasting_glucose": "mg/dL",
    "systolic_bp": "mmHg",
    "diastolic_bp": "mmHg",
    "bmi": "kg/m2",
    "hemoglobin": "g/dL",
    "ast": "U/L",
    "alt": "U/L",
    "gamma_gtp": "U/L",
    "creatinine": "mg/dL",
    "egfr": "mL/min/1.73m2",
}

# Maps Korean / abbreviated / alternative JSON keys to canonical English field names.
# Keys are lowercased for case-insensitive lookup.
KOREAN_KEY_ALIASES: dict[str, str] = {
    # fasting_glucose
    "fasting_glucose": "fasting_glucose",
    "공복혈당": "fasting_glucose",
    "혈당": "fasting_glucose",
    "glucose": "fasting_glucose",
    # systolic_bp
    "systolic_bp": "systolic_bp",
    "systolic": "systolic_bp",
    "수축기혈압": "systolic_bp",
    "수축기": "systolic_bp",
    # diastolic_bp
    "diastolic_bp": "diastolic_bp",
    "diastolic": "diastolic_bp",
    "이완기혈압": "diastolic_bp",
    "이완기": "diastolic_bp",
    # bmi
    "bmi": "bmi",
    "체질량지수": "bmi",
    "체질량": "bmi",
    # hemoglobin
    "hemoglobin": "hemoglobin",
    "혈색소": "hemoglobin",
    # ast
    "ast": "ast",
    "sgot": "ast",
    # alt
    "alt": "alt",
    "sgpt": "alt",
    # gamma_gtp
    "gamma_gtp": "gamma_gtp",
    "γ-gtp": "gamma_gtp",
    "γ_gtp": "gamma_gtp",
    "감마gtp": "gamma_gtp",
    "감마지티피": "gamma_gtp",
    "ggt": "gamma_gtp",
    # creatinine
    "creatinine": "creatinine",
    "크레아티닌": "creatinine",
    # egfr
    "egfr": "egfr",
    "e-gfr": "egfr",
    "사구체여과율": "egfr",
    "사구체": "egfr",
}


def normalize_text_regions(texts: Iterable[str]) -> str:
    return "\n".join(part.strip() for part in texts if part and part.strip())


def parse_health_fields(raw_text: str) -> dict[str, NormalizedField]:
    fields = {label: NormalizedField() for label in HEALTH_FIELD_LABELS}
    for label, (pattern, unit, _) in FIELD_PATTERNS.items():
        match = re.search(pattern, raw_text, flags=re.IGNORECASE)
        if not match:
            continue
        value = float(match.group(1))
        fields[label] = NormalizedField(
            value=value,
            unit=unit,
            confidence=0.7,
            source_text=match.group(0).strip(),
        )
        # systolic_bp pattern captures diastolic as group 2; skip if diastolic
        # already has a dedicated match from its own pattern
        if label == "systolic_bp" and match.lastindex and match.lastindex >= 2:
            if fields["diastolic_bp"].value is None:
                fields["diastolic_bp"] = NormalizedField(
                    value=float(match.group(2)),
                    unit=unit,
                    confidence=0.7,
                    source_text=match.group(0).strip(),
                )
    _parse_blood_pressure_measurement(raw_text, fields)
    _parse_split_korean_health_rows(raw_text, fields)
    return fields


def _parse_blood_pressure_measurement(raw_text: str, fields: dict[str, NormalizedField]) -> None:
    if fields["systolic_bp"].value is not None and fields["diastolic_bp"].value is not None:
        return
    match = re.search(r"혈\s*압\s*\(\s*최고\s*/\s*최저\s*\)([\s\S]{0,80})", raw_text)
    if not match:
        return
    numbers = [
        value
        for value in re.findall(r"\d+(?:\.\d+)?", match.group(1))
        if 30 <= float(value) <= 250
    ]
    if len(numbers) < 2:
        return
    source_text = f"혈압(최고/최저){match.group(1)}".strip()
    _set_health_field(fields, "systolic_bp", numbers[0], "mmHg", source_text)
    _set_health_field(fields, "diastolic_bp", numbers[1], "mmHg", source_text)


def _parse_split_korean_health_rows(raw_text: str, fields: dict[str, NormalizedField]) -> None:
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if not lines:
        return

    if fields["systolic_bp"].value is None or fields["diastolic_bp"].value is None:
        value_pair = _numbers_after_line_label(lines, ("혈압최고최저", "최고최저"), limit=6)
        if value_pair and len(value_pair[0]) >= 2:
            source_text = value_pair[1]
            _set_health_field(fields, "systolic_bp", value_pair[0][0], "mmHg", source_text)
            _set_health_field(fields, "diastolic_bp", value_pair[0][1], "mmHg", source_text)

    split_specs = {
        "fasting_glucose": (("공복혈당", "혈당"), "mg/dL"),
        "hemoglobin": (("혈색소", "빈혈"), "g/dL"),
        "bmi": (("체질량지수", "체질량"), "kg/m2"),
        "creatinine": (("혈청크레아티닌", "크레아티닌"), "mg/dL"),
        "egfr": (("신사구체여과율", "사구체여과율", "gfr"), "mL/min/1.73m2"),
    }
    for label, (aliases, unit) in split_specs.items():
        if fields[label].value is not None:
            continue
        found = _numbers_after_line_label(lines, aliases, limit=3)
        if found and found[0]:
            _set_health_field(fields, label, found[0][0], unit, found[1])


def _numbers_after_line_label(
    lines: list[str],
    aliases: tuple[str, ...],
    limit: int,
) -> tuple[list[str], str] | None:
    normalized_aliases = tuple(_normalize_key(alias) for alias in aliases)
    for index in range(len(lines)):
        window = lines[index : index + limit]
        normalized_window = _normalize_key(" ".join(window))
        if not any(alias in normalized_window for alias in normalized_aliases):
            continue
        numbers = re.findall(r"\d+(?:\.\d+)?", " ".join(window[1:]))
        if numbers:
            return numbers, " ".join(window)
    return None


def _set_health_field(
    fields: dict[str, NormalizedField],
    label: str,
    value: str,
    unit: str,
    source_text: str,
) -> None:
    try:
        fields[label] = NormalizedField(
            value=float(value),
            unit=unit,
            confidence=0.75,
            source_text=source_text.strip(),
        )
    except (TypeError, ValueError):
        pass


def parse_json_fields(text: str) -> dict[str, NormalizedField]:
    """Parse VLM JSON output, handling English and Korean field names and markdown fences."""
    fields: dict[str, NormalizedField] = {label: NormalizedField() for label in HEALTH_FIELD_LABELS}

    # Strip markdown code fences (```json ... ``` or ``` ... ```)
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", text).strip()

    match = re.search(r"\{[^{}]*\}", cleaned, re.DOTALL)
    if not match:
        return fields

    try:
        parsed: dict[str, Any] = json.loads(match.group())
    except json.JSONDecodeError:
        return fields

    for raw_key, raw_val in parsed.items():
        if raw_val is None:
            continue
        canonical = KOREAN_KEY_ALIASES.get(raw_key.lower().strip())
        if canonical is None:
            continue
        try:
            fields[canonical] = NormalizedField(
                value=float(raw_val),
                unit=FIELD_UNITS.get(canonical),
                confidence=0.85,
                source_text=str(raw_val),
            )
        except (TypeError, ValueError):
            pass

    return fields


class _HtmlTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] = []
        self._cell = ""
        self._in_cell = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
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
            self._row.append(_clean_cell(self._cell))
            self._in_cell = False

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell += data


def parse_paddleocr_vl_fields(raw_text: str) -> dict[str, NormalizedField]:
    fields = {label: NormalizedField() for label in HEALTH_FIELD_LABELS}
    parser = _HtmlTableParser()
    parser.feed(raw_text)

    rows = parser.rows if parser.rows else [[line] for line in raw_text.splitlines()]
    for row in rows:
        _parse_paddleocr_vl_row(row, fields)
    return fields


def _parse_paddleocr_vl_row(row: list[str], fields: dict[str, NormalizedField]) -> None:
    cells = [cell for cell in row if cell]
    if not cells:
        return
    row_text = " ".join(cells)
    row_key = _normalize_key(row_text)
    numbers = re.findall(r"\d+(?:\.\d+)?", row_text)

    if ("혈압" in row_key or "월암" in row_key or "좌고좌저" in row_key) and len(numbers) >= 2:
        _set_field(fields, "systolic_bp", numbers[0], "mmHg", row_text)
        _set_field(fields, "diastolic_bp", numbers[1], "mmHg", row_text)
        return

    for label, aliases in _PADDLEOCR_VL_ALIASES.items():
        if fields[label].value is not None:
            continue
        if not any(alias in row_key for alias in aliases):
            continue
        value = _first_number_after_label(cells, aliases) or (numbers[0] if numbers else None)
        if value is not None:
            _set_field(fields, label, value, FIELD_UNITS[label], row_text)


_PADDLEOCR_VL_ALIASES: dict[str, tuple[str, ...]] = {
    "fasting_glucose": ("공복혈당", "혈당", "당뇨질환"),
    "bmi": ("체질량지수", "체질땅지수", "체질량", "bmi"),
    "hemoglobin": ("혈색소", "hemoglobin"),
    "ast": ("ast", "sgot"),
    "alt": ("alt", "sgpt"),
    "gamma_gtp": ("감마지티피", "감마gtp", "γgtp", "ggt"),
    "creatinine": ("크레아티닌", "혈청크레아티닌", "creatinine"),
    "egfr": ("사구체여과율", "신사구체여과율", "egfr", "gfr"),
}


def _first_number_after_label(cells: list[str], aliases: tuple[str, ...]) -> str | None:
    for index, cell in enumerate(cells):
        if any(alias in _normalize_key(cell) for alias in aliases):
            tail = " ".join(cells[index + 1 :])
            match = re.search(r"\d+(?:\.\d+)?", tail)
            if match:
                return match.group(0)
    return None


def _set_field(
    fields: dict[str, NormalizedField],
    label: str,
    value: str,
    unit: str,
    source_text: str,
) -> None:
    try:
        fields[label] = NormalizedField(
            value=float(value),
            unit=unit,
            confidence=0.9,
            source_text=source_text.strip(),
        )
    except (TypeError, ValueError):
        pass


def _clean_cell(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _normalize_key(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z가-힣γ]+", "", text).lower()
