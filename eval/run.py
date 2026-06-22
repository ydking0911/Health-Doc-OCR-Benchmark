from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import requests

from eval.schema import GroundTruthDocument, load_ground_truth
from eval.score import DocumentScore, score_document, summarize_scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OCR benchmark against the FastAPI server.")
    parser.add_argument("--labels", default=os.getenv("EVAL_LABELS", "sample_data/synthetic/labels.json"))
    parser.add_argument("--image-root", default=os.getenv("EVAL_IMAGE_ROOT", "sample_data/synthetic"))
    parser.add_argument("--server-url", default=os.getenv("OCR_SERVER_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--models", default=os.getenv("OCR_MODELS", "paddleocr,glm_ocr,dots_ocr"))
    parser.add_argument("--results-dir", default=os.getenv("RESULTS_DIR", "results"))
    args = parser.parse_args()

    dataset = load_ground_truth(args.labels)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    for model in [part.strip() for part in args.models.split(",") if part.strip()]:
        rows: list[DocumentScore] = []
        detail_path = results_dir / f"{model}_document_scores.csv"
        with detail_path.open("w", newline="", encoding="utf-8") as fp:
            writer = None
            for document in dataset.documents:
                prediction = call_ocr(args.server_url, model, document, Path(args.image_root))

                raw_text = prediction.get("raw", {}).get("text", "")
                print(f"\n[{model}] {document.document_id} — raw OCR output:")
                print("-" * 60)
                print(raw_text[:3000] if raw_text else "(empty)")
                print("-" * 60)
                raw_path = results_dir / f"{model}_{document.document_id}_raw.txt"
                raw_path.write_text(raw_text, encoding="utf-8")

                score = score_document(
                    model=model,
                    truth=document,
                    prediction=prediction,
                    latency_ms=prediction.get("meta", {}).get("latency_ms") or 0,
                    vram_mb=prediction.get("meta", {}).get("gpu_vram_mb"),
                )
                rows.append(score)
                row = score.to_csv_row()
                if writer is None:
                    writer = csv.DictWriter(fp, fieldnames=list(row.keys()))
                    writer.writeheader()
                writer.writerow(row)
                fp.flush()

        summary_path = results_dir / "summary.csv"
        append_summary(summary_path, summarize_scores(rows))


def call_ocr(server_url: str, model: str, document: GroundTruthDocument, image_root: Path) -> dict[str, Any]:
    if not document.image_path:
        raise ValueError(f"Document {document.document_id} has no image_path")
    image_path = image_root / document.image_path
    with image_path.open("rb") as fp:
        response = requests.post(
            f"{server_url.rstrip('/')}/ocr",
            params={"provider": model},
            files={"file": (image_path.name, fp, "application/octet-stream")},
            timeout=120,
        )
    response.raise_for_status()
    return response.json()


def append_summary(path: Path, row: dict[str, Any]) -> None:
    existing: list[dict[str, Any]] = []
    if path.exists():
        with path.open("r", newline="", encoding="utf-8") as fp:
            existing = list(csv.DictReader(fp))
        existing = [item for item in existing if item.get("model") != row["model"]]
    existing.append({key: str(value) for key, value in row.items()})
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerows(existing)


if __name__ == "__main__":
    main()
