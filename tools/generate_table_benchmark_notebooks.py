from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": dedent(source).strip().splitlines(True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(source).strip().splitlines(True),
    }


COMMON = r'''
import csv, json, math, os, re, statistics, tempfile, time
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image
import torch

LABELS_PATH = Path("/content/Health-Doc-OCR-Benchmark/sample_data/synthetic/labels.json")
IMAGE_ROOT = LABELS_PATH.parent
RESULTS_ROOT = Path("/content/results")
DOCUMENT_LIMIT = None

ALIASES = {
    "fasting_glucose": ("공복혈당", "혈당", "glucose"),
    "systolic_bp": ("수축기혈압", "최고혈압", "혈압최고최저"),
    "diastolic_bp": ("이완기혈압", "최저혈압", "혈압최고최저"),
    "bmi": ("체질량지수", "체질량", "bmi"),
    "hemoglobin": ("혈색소", "빈혈", "hemoglobin"),
    "ast": ("ast", "sgot"), "alt": ("alt", "sgpt"),
    "gamma_gtp": ("감마gtp", "감마지티피", "γgtp", "ggt"),
    "creatinine": ("크레아티닌", "creatinine"),
    "egfr": ("사구체여과율", "egfr", "gfr"),
}
UNITS = {"fasting_glucose":"mg/dL", "systolic_bp":"mmHg", "diastolic_bp":"mmHg",
         "bmi":"kg/m2", "hemoglobin":"g/dL", "ast":"U/L", "alt":"U/L",
         "gamma_gtp":"U/L", "creatinine":"mg/dL", "egfr":"mL/min/1.73m2"}
STATUSES = ("parsed", "ocr_missing", "cell_unmapped", "ambiguous", "invalid")

def mask_sensitive_text(text):
    text = re.sub(r"\b\d{6}\s*[- ]?\s*[1-4]\d{6}\b", "[RRN]", str(text))
    text = re.sub(r"\b01[016789][ -]?\d{3,4}[ -]?\d{4}\b", "[PHONE]", text)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL]", text)
    text = re.sub(r"((?:성명|이름|수검자)\s*[:：]?\s*)[가-힣]{2,5}", r"\1[NAME]", text)
    text = re.sub(r"((?:환자|차트|등록)\s*(?:번호|ID)\s*[:：]?\s*)[A-Za-z0-9-]+", r"\1[ID]", text, flags=re.I)
    return text

def mask_nested(value):
    if isinstance(value, str): return mask_sensitive_text(value)
    if isinstance(value, list): return [mask_nested(item) for item in value]
    if isinstance(value, dict): return {key: mask_nested(item) for key, item in value.items()}
    return value

def load_documents():
    payload = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    docs = payload.get("documents", payload) if isinstance(payload, dict) else payload
    return docs[:DOCUMENT_LIMIT] if DOCUMENT_LIMIT else docs

def image_path_for(doc):
    path = Path(doc.get("image_path") or f"{doc['document_id']}.png")
    return path if path.is_absolute() else IMAGE_ROOT / path

def plain_bbox(box):
    values = torch.as_tensor(box, dtype=torch.float32)
    if values.ndim == 2:
        return [float(values[:,0].min()), float(values[:,1].min()), float(values[:,0].max()), float(values[:,1].max())]
    return [float(v) for v in values.flatten()[:4]]

def normalize_key(text):
    return re.sub(r"[^0-9a-z가-힣γ]", "", str(text).lower())

def normalize_cells(cells, raw_text):
    fields, diagnostics = {}, {}
    normalized_raw = normalize_key(raw_text)
    for label, aliases in ALIASES.items():
        candidates = [c for c in cells if any(normalize_key(a) in normalize_key(c.get("text", "")) for a in aliases)]
        row_candidates = []
        for candidate in candidates:
            row_candidates.extend(c for c in cells if c.get("row_index") == candidate.get("row_index"))
        numbers = []
        for cell in row_candidates:
            numbers.extend((m.group(0), cell) for m in re.finditer(r"(?<!\d)\d+(?:\.\d+)?", cell.get("text", "")))
        if label in ("systolic_bp", "diastolic_bp") and len(numbers) >= 2:
            index = 0 if label == "systolic_bp" else 1
            numbers = [numbers[index]]
        status, reason = "parsed", "mapped label row to measured value"
        if not candidates:
            label_seen = any(normalize_key(a) in normalized_raw for a in aliases)
            status, reason = ("cell_unmapped", "label exists in OCR but is not assigned to a cell") if label_seen else ("ocr_missing", "no plausible OCR label")
        elif not numbers:
            status, reason = "invalid", "label cell has no numeric candidate"
        elif len({value for value, _ in numbers}) > 3:
            status, reason = "ambiguous", "too many numeric candidates in label row"
        diagnostics[label] = {"status": status, "candidate_cells": candidates + row_candidates, "parser_reason": reason}
        if status == "parsed":
            value, source = numbers[0]
            fields[label] = {"value": float(value), "unit": UNITS[label], "confidence": source.get("ocr_confidence") or 0.7, "source_text": source.get("text")}
        else:
            fields[label] = {"value": None, "unit": UNITS[label], "confidence": 0.0, "source_text": None}
    return fields, diagnostics

def score(doc, fields, diagnostics, latency_ms, vram_mb, cell_count):
    truth = doc.get("fields", {})
    correct = missing = critical = 0
    for label, spec in truth.items():
        expected = spec.get("value") if isinstance(spec, dict) else spec
        actual = fields.get(label, {}).get("value")
        if actual is None: missing += 1
        elif abs(float(actual) - float(expected)) < 1e-6: correct += 1
        else: critical += 1
    total = len(truth)
    count = lambda status: sum(d.get("status") == status for d in diagnostics.values())
    return {"model": MODEL_ID, "document_id": doc["document_id"], "total_fields": total,
            "correct_fields": correct, "missing_fields": missing, "critical_errors": critical,
            "field_accuracy": correct / total if total else 0, "missing_rate": missing / total if total else 0,
            "critical_error_rate": critical / total if total else 0,
            "table_cell_match_rate": count("parsed") / total if total else 0,
            "ocr_missing_rate": count("ocr_missing") / total if total else 0,
            "parser_missing_rate": sum(count(s) for s in ("cell_unmapped", "ambiguous", "invalid")) / total if total else 0,
            "latency_ms": latency_ms, "vram_mb": vram_mb, "table_cells": cell_count}

def gpu_start():
    if torch.cuda.is_available():
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

def gpu_finish():
    if not torch.cuda.is_available(): return 0
    torch.cuda.synchronize()
    return round(torch.cuda.max_memory_allocated() / 1024 / 1024)

def percentile95(values):
    values = sorted(values)
    return values[max(0, math.ceil(len(values) * .95) - 1)] if values else 0

def write_outputs(predictions, rows, model_versions):
    out = RESULTS_ROOT / MODEL_ID; raw_dir = out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (out / "predictions.json").write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys())); writer.writeheader(); writer.writerows(rows)
    total_fields = sum(r["total_fields"] for r in rows) or 1
    summary = {"model": MODEL_ID, "documents": len(rows), "successful_documents": len(rows), "failed_documents": 0,
               "field_accuracy": sum(r["correct_fields"] for r in rows) / total_fields,
               "missing_rate": sum(r["missing_fields"] for r in rows) / total_fields,
               "critical_error_rate": sum(r["critical_errors"] for r in rows) / total_fields,
               "table_cell_match_rate": statistics.mean(r["table_cell_match_rate"] for r in rows),
               "ocr_missing_rate": statistics.mean(r["ocr_missing_rate"] for r in rows),
               "parser_missing_rate": statistics.mean(r["parser_missing_rate"] for r in rows),
               "avg_latency_ms": statistics.mean(r["latency_ms"] for r in rows),
               "p95_latency_ms": percentile95([r["latency_ms"] for r in rows]),
               "max_vram_mb": max(r["vram_mb"] or 0 for r in rows), "model_versions": model_versions,
               "generated_at": datetime.now(timezone.utc).isoformat()}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary
'''


TABLE_PIPELINE = r'''
from paddleocr import PaddleOCR
from transformers import AutoImageProcessor, TableTransformerForObjectDetection

TABLE_MODEL = "microsoft/table-transformer-structure-recognition"
ocr = PaddleOCR(text_detection_model_name="PP-OCRv5_mobile_det",
                text_recognition_model_name="korean_PP-OCRv5_mobile_rec",
                use_doc_orientation_classify=False, use_doc_unwarping=False,
                use_textline_orientation=False, device="gpu" if torch.cuda.is_available() else "cpu")
table_processor = AutoImageProcessor.from_pretrained(TABLE_MODEL)
table_model = TableTransformerForObjectDetection.from_pretrained(TABLE_MODEL).to("cuda" if torch.cuda.is_available() else "cpu").eval()

def payload(obj):
    for attr in ("json", "res"):
        value = getattr(obj, attr, None)
        if isinstance(value, dict): return value
    return obj

def flatten_ocr(result):
    regions = []
    def visit(obj):
        obj = payload(obj)
        if isinstance(obj, dict):
            texts = obj.get("rec_texts") or obj.get("texts") or []
            scores = obj.get("rec_scores") or obj.get("scores") or []
            boxes = obj.get("rec_polys") or obj.get("dt_polys") or obj.get("rec_boxes") or []
            for i, text in enumerate(texts):
                if str(text).strip(): regions.append({"text":str(text).strip(), "bbox":plain_bbox(boxes[i]), "confidence":float(scores[i]) if i < len(scores) else None})
            for value in obj.values(): visit(value)
        elif isinstance(obj, (list, tuple)):
            for value in obj: visit(value)
    visit(result)
    unique = {(r["text"], tuple(r["bbox"])): r for r in regions}
    return list(unique.values())

def intersection(a, b):
    return [max(a[0],b[0]), max(a[1],b[1]), min(a[2],b[2]), min(a[3],b[3])]

def assign_ocr_to_cells(image, regions):
    inputs = table_processor(images=image, return_tensors="pt").to(table_model.device)
    with torch.no_grad(): outputs = table_model(**inputs)
    result = table_processor.post_process_object_detection(outputs, threshold=.65, target_sizes=torch.tensor([image.size[::-1]]))[0]
    detected = []
    for score, label, box in zip(result["scores"], result["labels"], result["boxes"]):
        detected.append({"label":table_model.config.id2label[int(label)], "bbox":plain_bbox(box), "score":float(score)})
    rows = sorted((d for d in detected if "row" in d["label"]), key=lambda d:d["bbox"][1])
    cols = sorted((d for d in detected if "column" in d["label"]), key=lambda d:d["bbox"][0])
    cells = []
    for ri, row in enumerate(rows):
        for ci, col in enumerate(cols):
            box = intersection(row["bbox"], col["bbox"])
            if box[2] <= box[0] or box[3] <= box[1]: continue
            assigned = [r for r in regions if box[0] <= (r["bbox"][0]+r["bbox"][2])/2 <= box[2] and box[1] <= (r["bbox"][1]+r["bbox"][3])/2 <= box[3]]
            assigned.sort(key=lambda r:(r["bbox"][1], r["bbox"][0]))
            cells.append({"page":1, "row_index":ri, "column_index":ci, "row_span":1, "column_span":1,
                          "bbox":box, "text":" ".join(r["text"] for r in assigned),
                          "ocr_confidence":statistics.mean([r["confidence"] for r in assigned if r["confidence"] is not None]) if assigned else None,
                          "structure_confidence":min(row["score"], col["score"])})
    return cells

def extract_document(path):
    image = Image.open(path).convert("RGB")
    regions = flatten_ocr(ocr.predict(str(path)))
    cells = assign_ocr_to_cells(image, regions)
    return regions, cells, "\n".join(r["text"] for r in regions)
'''


STRUCTURE_PIPELINE = r'''
from html.parser import HTMLParser
from paddleocr import PPStructureV3

pipeline = PPStructureV3(lang="korean", ocr_version="PP-OCRv5", use_table_recognition=True,
                         use_formula_recognition=False, use_seal_recognition=False,
                         use_doc_orientation_classify=False, use_doc_unwarping=False,
                         use_textline_orientation=False, device="gpu" if torch.cuda.is_available() else "cpu")

class TableHTMLParser(HTMLParser):
    def __init__(self): super().__init__(); self.rows=[]; self.row=[]; self.cell=""; self.in_cell=False
    def handle_starttag(self, tag, attrs):
        if tag == "tr": self.row=[]
        elif tag in ("td","th"): self.cell=""; self.in_cell=True
    def handle_data(self, data):
        if self.in_cell: self.cell += data
    def handle_endtag(self, tag):
        if tag in ("td","th"): self.row.append(self.cell.strip()); self.in_cell=False
        elif tag == "tr" and self.row: self.rows.append(self.row)

def object_payload(obj):
    for attr in ("json", "res"):
        value = getattr(obj, attr, None)
        if isinstance(value, dict): return value
    try: return dict(obj)
    except Exception: return obj

def collect_structure(result):
    texts, htmls, regions = [], [], []
    def visit(obj):
        obj = object_payload(obj)
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key in ("html", "pred_html") and isinstance(value, str): htmls.append(value)
                elif key in ("rec_texts", "texts") and isinstance(value, list): texts.extend(str(v) for v in value)
                else: visit(value)
        elif isinstance(obj, (list, tuple)):
            for value in obj: visit(value)
    visit(result)
    cells=[]
    for html in htmls:
        parser=TableHTMLParser(); parser.feed(html)
        for ri, row in enumerate(parser.rows):
            for ci, text in enumerate(row):
                cells.append({"page":1,"row_index":ri,"column_index":ci,"row_span":1,"column_span":1,
                              "bbox":None,"text":text,"ocr_confidence":None,"structure_confidence":None})
    raw_text="\n".join(texts + htmls)
    return regions, cells, raw_text

def extract_document(path):
    result = list(pipeline.predict(str(path)))
    return collect_structure(result)
'''


RUN = r'''
def run_benchmark():
    predictions, rows = [], []
    out = RESULTS_ROOT / MODEL_ID; (out / "raw").mkdir(parents=True, exist_ok=True)
    for doc in load_documents():
        path = image_path_for(doc)
        if not path.exists(): raise FileNotFoundError(f"Missing image: {path}")
        gpu_start(); started = time.perf_counter()
        regions, cells, raw_text = extract_document(path)
        latency_ms = round((time.perf_counter() - started) * 1000); vram_mb = gpu_finish()
        fields, diagnostics = normalize_cells(cells, raw_text)
        prediction = {"document_id":doc["document_id"], "normalized_fields":fields, "diagnostics":diagnostics}
        predictions.append(prediction)
        rows.append(score(doc, fields, diagnostics, latency_ms, vram_mb, len(cells)))
        safe = {"document_id":doc["document_id"], "raw_text":mask_sensitive_text(raw_text),
                "regions":[{**r, "text":mask_sensitive_text(r.get("text",""))} for r in regions],
                "cells":[{**c, "text":mask_sensitive_text(c.get("text",""))} for c in cells], "diagnostics":mask_nested(diagnostics)}
        (out / "raw" / f"{doc['document_id']}.json").write_text(json.dumps(safe, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(rows[-1])
    return write_outputs(predictions, rows, MODEL_VERSIONS)

summary = run_benchmark()
'''


def notebook(title: str, model_id: str, setup: str, pipeline: str, versions: str) -> dict:
    return {
        "cells": [
            markdown(f"# {title}\n\n동일한 결과 계약으로 정확도, 누락, 파서 실패, 지연 시간과 VRAM을 출력합니다."),
            code(setup),
            code(f'MODEL_ID = "{model_id}"\n{versions}\n' + COMMON),
            code(pipeline),
            code(RUN),
        ],
        "metadata": {"accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    specs = [
        (
            "ocr_PP_OCRv5_Korean_TableTransformer.ipynb",
            notebook(
                "PP-OCRv5 Korean + Table Transformer 벤치마크",
                "pp_ocrv5_korean_table_transformer",
                '''
                !git clone -q https://github.com/PaddlePaddle/PaddleOCR.git /content/PaddleOCR || true
                !python -m pip uninstall -y paddlepaddle paddlepaddle-gpu
                !python -m pip install -q paddlepaddle-gpu==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
                !python -m pip install -q "paddleocr>=3.3.0" "transformers>=4.52" accelerate
                print("설치 완료: 런타임을 다시 시작한 뒤 이 셀은 건너뛰고 다음 셀부터 실행하세요.")
                ''',
                TABLE_PIPELINE,
                'MODEL_VERSIONS = {"ocr":"korean_PP-OCRv5_mobile_rec", "structure":"microsoft/table-transformer-structure-recognition"}',
            ),
        ),
        (
            "ocr_PP_StructureV3_Korean.ipynb",
            notebook(
                "PP-StructureV3 + Korean OCR 벤치마크",
                "pp_structurev3_korean",
                '''
                !git clone -q https://github.com/PaddlePaddle/PaddleOCR.git /content/PaddleOCR || true
                !python -m pip uninstall -y paddlepaddle paddlepaddle-gpu
                !python -m pip install -q paddlepaddle-gpu==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
                !python -m pip install -q "paddleocr[doc-parser]>=3.3.0" paddlex
                print("설치 완료: 런타임을 다시 시작한 뒤 이 셀은 건너뛰고 다음 셀부터 실행하세요.")
                ''',
                STRUCTURE_PIPELINE,
                'MODEL_VERSIONS = {"pipeline":"PP-StructureV3", "ocr":"korean_PP-OCRv5_mobile_rec", "korean_fallback":False}',
            ),
        ),
    ]
    for filename, payload in specs:
        path = ROOT / "colab" / filename
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
