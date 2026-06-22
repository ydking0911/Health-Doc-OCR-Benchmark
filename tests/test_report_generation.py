import json

from report.generate_report import extended_metrics_table, read_summary_jsons


def test_read_summary_jsons_skips_malformed_summaries(tmp_path, capsys):
    valid = tmp_path / "valid" / "summary.json"
    valid.parent.mkdir()
    valid.write_text(json.dumps({
        "model": "pp_structurev3_korean",
        "documents": 2,
        "field_accuracy": 0.7,
        "missing_rate": 0.2,
        "critical_error_rate": 0.1,
        "avg_latency_ms": 1200,
        "max_vram_mb": 900,
    }), encoding="utf-8")
    broken = tmp_path / "broken" / "summary.json"
    broken.parent.mkdir()
    broken.write_text("{broken", encoding="utf-8")

    rows = read_summary_jsons(tmp_path)

    assert [row["model"] for row in rows] == ["pp_structurev3_korean"]
    assert "Skipping invalid summary" in capsys.readouterr().err


def test_extended_metrics_table_renders_optional_values_as_na():
    table = extended_metrics_table([{
        "model": "pp_ocrv5_korean_table_transformer",
        "table_cell_match_rate": 0.75,
        "ocr_missing_rate": 0.1,
    }])

    assert "pp_ocrv5_korean_table_transformer" in table
    assert "0.750" in table
    assert "N/A" in table
