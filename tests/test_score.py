from eval.score import score_document, summarize_scores
from eval.schema import GroundTruthDocument, GroundTruthField


def test_score_document_counts_field_accuracy_missing_and_critical_flip():
    truth = GroundTruthDocument(
        document_id="synthetic-001",
        fields={
            "fasting_glucose": GroundTruthField(value=105, unit="mg/dL"),
            "systolic_bp": GroundTruthField(value=118, unit="mmHg"),
            "alt": GroundTruthField(value=22, unit="U/L"),
        },
    )
    prediction = {
        "normalized_fields": {
            "fasting_glucose": {"value": 155, "unit": "mg/dL", "confidence": 0.91},
            "systolic_bp": {"value": 118, "unit": "mmHg", "confidence": 0.97},
            "alt": {"value": None, "unit": "U/L", "confidence": 0.0},
        }
    }

    result = score_document("glm_ocr", truth, prediction, latency_ms=1200, vram_mb=4200)

    assert result.total_fields == 3
    assert result.correct_fields == 1
    assert result.missing_fields == 1
    assert result.critical_errors == 1
    assert result.field_accuracy == 1 / 3
    assert result.missing_rate == 1 / 3
    assert result.critical_error_rate == 1 / 3


def test_summarize_scores_aggregates_model_metrics():
    truth = GroundTruthDocument(
        document_id="synthetic-002",
        fields={"bmi": GroundTruthField(value=24.0, unit="kg/m2")},
    )
    rows = [
        score_document("paddleocr", truth, {"normalized_fields": {"bmi": {"value": 24.0}}}, 100, 1000),
        score_document("paddleocr", truth, {"normalized_fields": {"bmi": {"value": 28.0}}}, 200, 1100),
    ]

    summary = summarize_scores(rows)

    assert summary["model"] == "paddleocr"
    assert summary["documents"] == 2
    assert summary["field_accuracy"] == 0.5
    assert summary["avg_latency_ms"] == 150
    assert summary["max_vram_mb"] == 1100
