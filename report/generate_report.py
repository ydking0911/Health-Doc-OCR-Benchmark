from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


METRIC_COLUMNS = ["field_accuracy", "critical_error_rate", "missing_rate", "avg_latency_ms", "max_vram_mb"]
REQUIRED_SUMMARY_COLUMNS = {"model", "documents", *METRIC_COLUMNS}
EXTENDED_METRIC_COLUMNS = [
    "table_cell_match_rate",
    "ocr_missing_rate",
    "parser_missing_rate",
    "p95_latency_ms",
    "max_vram_mb",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark markdown and chart from results CSV.")
    parser.add_argument("--summary", default="results/summary.csv")
    parser.add_argument("--output", default="report/ocr-benchmark-report.md")
    parser.add_argument("--chart", default="report/model_metrics.png")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    rows = read_rows(Path(args.summary))
    rows = merge_rows(rows, read_summary_jsons(Path(args.results_dir)))
    chart_path = Path(args.chart)
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    write_chart(rows, chart_path)
    write_markdown(rows, Path(args.output), chart_path)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def read_summary_jsons(results_dir: Path) -> list[dict[str, Any]]:
    if not results_dir.exists():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(results_dir.rglob("summary.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not REQUIRED_SUMMARY_COLUMNS.issubset(payload):
                raise ValueError("required summary fields are missing")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"Skipping invalid summary {path}: {exc}", file=sys.stderr)
            continue
        rows.append(payload)
    return sorted(rows, key=lambda row: str(row["model"]))


def merge_rows(csv_rows: list[dict[str, Any]], json_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_model = {str(row["model"]): row for row in csv_rows}
    for row in json_rows:
        by_model[str(row["model"])] = row
    return list(by_model.values())


def write_chart(rows: list[dict[str, str]], path: Path) -> None:
    models = [row["model"] for row in rows]
    accuracy = [float(row["field_accuracy"]) for row in rows]
    critical = [float(row["critical_error_rate"]) for row in rows]
    missing = [float(row["missing_rate"]) for row in rows]
    latency = [float(row["avg_latency_ms"]) for row in rows]

    COLORS = ["#2563eb", "#dc2626", "#16a34a", "#d97706"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    specs = [
        (axes[0], accuracy, "Field Accuracy",        True),
        (axes[1], critical, "Critical Error Rate ↓", True),
        (axes[2], missing,  "Missing Rate ↓",        True),
        (axes[3], latency,  "Avg Latency (ms) ↓",    False),
    ]
    for ax, values, title, pct in specs:
        bars = ax.bar(models, values, color=COLORS[: len(models)])
        ax.set_title(title, fontsize=12)
        if pct:
            ax.set_ylim(0, 1)
        for bar, val in zip(bars, values):
            label = f"{val:.3f}" if pct else f"{val:.0f}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    label, ha="center", va="bottom", fontsize=10)
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_markdown(rows: list[dict[str, str]], output_path: Path, chart_path: Path) -> None:
    table = markdown_table(rows)
    extended_table = extended_metrics_table(rows)
    relative_chart = chart_path.name if chart_path.parent == output_path.parent else str(chart_path)
    content = f"""# OCR Benchmark Report

## 배경: 어떤 OCR을 프로덕션에 쓸 것인가?

든든은 한국 국가 일반건강검진 결과통보서에서 표 안의 검사 수치를 추출해야 한다. 이 평가는 일반 문서 OCR의 문자 정확도보다 필드 정확도와 치명 오류율, 즉 의학적 판정을 뒤집는 숫자 오독을 우선한다. 절대 정확도보다 상대 우열에 의미가 있다.

## 평가 방법론

- 동일 평가셋, 동일 FastAPI 인터페이스, 동일 채점 코드로 모델을 순차 실행한다.
- 정답 라벨은 `document_id`, 비공개 이미지 경로, 필드별 값/단위만 가진 JSON으로 관리한다.
- 실데이터는 비공개 GCS 버킷 또는 로컬 보안 경로에만 둔다. 공개 저장소에는 합성 더미만 포함한다.
- 지표는 필드 정확도, 치명 오류율, 누락률, 평균 지연 시간, 최대 VRAM 사용량이다.

## 핵심 결과

{table}

![Model metrics]({relative_chart})

## 한국어 표 구조 파이프라인 비교

{extended_table}

OCR 누락률과 파서 누락률은 인식 실패와 구조 매핑 실패를 분리하기 위한 진단 지표다. 현재 단일 문서 결과만으로 모델 간 일반적인 우열을 확정하지 않는다.

## 트레이드오프 분석

- 전통 툴킷 계열(일반 PaddleOCR, lang="korean")은 결정론적이고 숫자 환각 위험이 낮지만, flat-text라 라벨↔값 매핑 후처리가 필요하다. (PP-StructureV3는 레이아웃 모델이 한국어 미지원이라 폐기)
- VLM 계열(GLM-OCR, dots.ocr)은 레이아웃과 문맥을 활용하기 쉽고 JSON 출력 통제가 유연하지만, 숫자 환각과 재현성 검증이 별도 필요하다.
- L4 16GB 단일 GPU에서는 모델 크기, 콜드스타트, pages/sec가 운영 비용을 직접 좌우한다.
- 민감 건강정보는 외부 API 전송보다 자가호스팅 경로가 기본값이다.

## 결론

채택 모델: `<fill-after-benchmark>`

재검토 조건: 치명 오류율이 목표치를 넘거나, L4 16GB에서 처리량/콜드스타트가 제품 SLA를 만족하지 못하거나, 한 달 내 FastAPI 통합과 모니터링 구성이 어렵다고 판단될 때 재평가한다.

## 테스트 환경

- GCP Compute Engine `g2-standard-4`
- NVIDIA L4 16GB 1장
- Spot VM
- Deep Learning VM 이미지, CUDA 12.x, PyTorch 포함
- 평가셋과 결과 원본은 비공개 GCS 버킷에 저장

## How to Run

```bash
cp .env.example .env
bash setup/setup.sh
source .venvs/paddleocr/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000
python -m eval.run --labels sample_data/synthetic/labels.json --image-root sample_data/synthetic
python report/generate_report.py
```
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")


def markdown_table(rows: list[dict[str, str]]) -> str:
    headers = ["model", "documents", *METRIC_COLUMNS]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(format_value(row.get(header, "")) for header in headers) + " |")
    return "\n".join(lines)


def extended_metrics_table(rows: list[dict[str, Any]]) -> str:
    headers = ["model", *EXTENDED_METRIC_COLUMNS]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        values = [str(row.get("model", "N/A"))]
        values.extend(format_optional_value(row.get(header)) for header in EXTENDED_METRIC_COLUMNS)
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def format_optional_value(value: Any) -> str:
    if value is None or value == "":
        return "N/A"
    return format_value(value)


def format_value(value: str) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if 0 <= numeric <= 1:
        return f"{numeric:.3f}"
    return f"{numeric:.1f}"


if __name__ == "__main__":
    main()
