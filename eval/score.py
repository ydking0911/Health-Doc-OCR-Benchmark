from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any

from eval.schema import GroundTruthDocument


THRESHOLDS: dict[str, list[tuple[float, str]]] = {
    "fasting_glucose": [(100, "normal"), (126, "prediabetes"), (float("inf"), "diabetes_suspected")],
    "systolic_bp": [(120, "normal"), (140, "caution"), (float("inf"), "hypertension_suspected")],
    "diastolic_bp": [(80, "normal"), (90, "caution"), (float("inf"), "hypertension_suspected")],
    "bmi": [(18.5, "underweight"), (23, "normal"), (25, "overweight"), (float("inf"), "obesity")],
    "hemoglobin": [(12, "low"), (17.5, "normal"), (float("inf"), "high")],
    "ast": [(41, "normal"), (float("inf"), "abnormal")],
    "alt": [(41, "normal"), (float("inf"), "abnormal")],
    "gamma_gtp": [(64, "normal"), (float("inf"), "abnormal")],
    "creatinine": [(1.3, "normal"), (float("inf"), "abnormal")],
    "egfr": [(60, "low"), (float("inf"), "normal")],
}


@dataclass(frozen=True)
class DocumentScore:
    model: str
    document_id: str
    total_fields: int
    correct_fields: int
    missing_fields: int
    critical_errors: int
    field_accuracy: float
    missing_rate: float
    critical_error_rate: float
    latency_ms: int
    vram_mb: int | None

    def to_csv_row(self) -> dict[str, Any]:
        return asdict(self)


def score_document(
    model: str,
    truth: GroundTruthDocument,
    prediction: dict[str, Any],
    latency_ms: int,
    vram_mb: int | None,
) -> DocumentScore:
    predicted_fields = prediction.get("normalized_fields", {})
    total = len(truth.fields)
    correct = 0
    missing = 0
    critical = 0

    for label, expected in truth.fields.items():
        predicted = predicted_fields.get(label, {})
        actual_value = _extract_value(predicted)
        if actual_value is None:
            missing += 1
            continue
        if _values_equal(expected.value, actual_value):
            correct += 1
        if _is_critical_flip(label, expected.value, actual_value):
            critical += 1

    return DocumentScore(
        model=model,
        document_id=truth.document_id,
        total_fields=total,
        correct_fields=correct,
        missing_fields=missing,
        critical_errors=critical,
        field_accuracy=_rate(correct, total),
        missing_rate=_rate(missing, total),
        critical_error_rate=_rate(critical, total),
        latency_ms=latency_ms,
        vram_mb=vram_mb,
    )


def summarize_scores(rows: list[DocumentScore]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Cannot summarize an empty score list")
    total_fields = sum(row.total_fields for row in rows)
    correct_fields = sum(row.correct_fields for row in rows)
    missing_fields = sum(row.missing_fields for row in rows)
    critical_errors = sum(row.critical_errors for row in rows)
    return {
        "model": rows[0].model,
        "documents": len(rows),
        "total_fields": total_fields,
        "field_accuracy": _rate(correct_fields, total_fields),
        "missing_rate": _rate(missing_fields, total_fields),
        "critical_error_rate": _rate(critical_errors, total_fields),
        "avg_latency_ms": mean(row.latency_ms for row in rows),
        "max_vram_mb": max((row.vram_mb or 0 for row in rows), default=0),
    }


def classify(label: str, value: Any) -> str | None:
    numeric = _to_float(value)
    if numeric is None or label not in THRESHOLDS:
        return None
    for upper_bound, category in THRESHOLDS[label]:
        if numeric < upper_bound:
            return category
    return None


def _is_critical_flip(label: str, expected: Any, actual: Any) -> bool:
    expected_class = classify(label, expected)
    actual_class = classify(label, actual)
    return expected_class is not None and actual_class is not None and expected_class != actual_class


def _extract_value(predicted: Any) -> Any:
    if isinstance(predicted, dict):
        return predicted.get("value")
    return getattr(predicted, "value", predicted)


def _values_equal(expected: Any, actual: Any) -> bool:
    expected_num = _to_float(expected)
    actual_num = _to_float(actual)
    if expected_num is not None and actual_num is not None:
        return abs(expected_num - actual_num) < 1e-6
    return expected == actual


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0
