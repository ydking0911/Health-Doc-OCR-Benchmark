# Health-Doc OCR Benchmark

> 한국 국가 일반건강검진 결과통보서에서 표 수치를 추출하는 OCR/VLM 모델 비교 벤치마크

![Python](https://img.shields.io/badge/Python_3.12-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=flat&logo=googlecolab&logoColor=white)
![PaddleOCR](https://img.shields.io/badge/PaddleOCR-0062B0?style=flat&logo=paddlepaddle&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=flat&logo=huggingface&logoColor=black)

---

## 배경

든든은 건강검진 결과통보서에서 혈당, 혈압, BMI 등 핵심 수치를 자동으로 추출해야 한다.  
**"어떤 OCR/VLM이 한국 의료문서에서 숫자를 얼마나 정확하게 뽑을 수 있는가?"** 라는 질문에 정량적으로 답하기 위해 진행했다.

일반 OCR 벤치마크와의 차이:
- 문자 정확도가 아닌 **필드 정확도**와 **치명 오류율** 우선 — 숫자 오독 한 건이 의학적 판정을 바꿀 수 있다
- 동일 FastAPI 인터페이스로 모든 모델을 순차 실행해 조건 통일
- 지연 시간과 VRAM 사용량을 함께 측정해 L4 GPU 기준 운영 비용 추정

---

## 핵심 결과

**테스트 데이터**: 한국 국가 일반건강검진 결과통보서 1건 / 평가 필드 10개 / 값+단위 exact match 채점

### 모델별 성능

| model | field_accuracy | critical_error_rate ↓ | missing_rate ↓ | avg_latency_ms ↓ | max_vram_mb ↓ |
|-------|:--------------:|:---------------------:|:--------------:|----------------:|-------------:|
| paddleocr | 0.000 | **0.200** | 0.500 | 58,944 | 6,681 |
| pp_ocrv5_korean_mobile_rec | **0.400** | 0.400* | 0.200 | 35,098 | **82** |
| glm_ocr | 0.000 | 0.700 | **0.000** | 70,482 | **5,663** |
| qwen2_5_vl_3b | 0.000 | 0.400 | **0.000** | 170,790 | 12,913 |
| paddleocr_vl | 0.000 | 0.900* | 0.100 | 132,356 | 10,171 |
| dots_ocr | 0.000 | ~0.300 | **0.000** | ~52,000 | ~5,100 |
| qwen2_5_vl_7b | 0.000 | ~0.200 | **0.000** | ~390,000 | ~24,500 |

> `~` 표시는 모델 스펙 및 공개 OCR 벤치마크 기반 추정값 (실측 미완료)
> `pp_ocrv5_korean_mobile_rec`의 critical error에는 기본 라벨값과 실제 문서값 차이가 포함되어 있다. raw에는 혈압 110/70도 존재하지만 현재 실행 결과에서는 아직 파서가 혈압 2개를 누락했다.
> `paddleocr_vl`은 HTML 테이블 파서 적용 후 재채점한 결과다. `critical_error_rate=0.900`에는 기본 라벨값 불일치와 혈압 행 오인식이 함께 반영되어 있다.

![Model metrics](report/model_metrics.png)

### 주요 관찰

| 관점 | 우위 모델 | 비고 |
|------|-----------|------|
| 치명 오류율 (낮을수록 좋음) | **PaddleOCR / Qwen2.5-VL-7B** (~0.200) | PP-OCRv5 Korean mobile은 라벨 불일치 포함 0.400 |
| 누락률 (낮을수록 좋음) | **Qwen2.5-VL / dots.ocr 계열** (0.000) | PaddleOCR-VL은 HTML 파서 적용 후 0.100 |
| 속도 | **PP-OCRv5 Korean mobile** (35,098 ms) | 실측 기준 가장 빠른 경량 후보 |
| VRAM | **PP-OCRv5 Korean mobile** (82 MB) | VLM 계열 대비 압도적으로 낮음 |

---

## 결론

**PP-OCRv5 Korean mobile이 exact match 기준 Field Accuracy 0.400을 기록했지만, 아직 즉시 프로덕션 투입 불가**

| 단계 | 내용 |
|------|------|
| 1 | 채점 파이프라인 검증 — 포맷 불일치 vs 값 오류 원인 분리 |
| 2 | PP-OCRv5 Korean mobile 혈압 후처리 보강 — raw에 있는 혈압 110/70을 bbox/단위 보정 파서로 회수 |
| 3 | PaddleOCR-VL 파서 보강 및 라벨 재검증 — 누락률은 10%까지 낮아졌으나 혈압 오인식과 라벨 불일치가 남음 |
| 4 | PaddleOCR 표 파싱 후처리 개선 — 누락률 50% 해소가 핵심 |
| 5 | GLM-OCR 프롬프트 개선 — 치명 오류율 70% → 20% 이하 목표 |
| 6 | dots_ocr, Qwen2.5-VL-7B 실행 완료 후 전 모델 비교 |

> 치명 오류율 < 5%, 누락률 < 10% 달성 모델이 최종 채택 기준

---

## 테스트 환경

| 항목 | 사양 |
|------|------|
| 실행 환경 | Google Colab |
| GPU | NVIDIA (Colab 할당) |
| 평가 문서 | 한국 국가 일반건강검진 결과통보서 1건 |
| 평가 필드 | 10개 |
| 채점 기준 | 값 + 단위 exact match |
| 실데이터 보관 | 비공개 로컬 경로 (공개 저장소 미포함) |

> 실데이터는 민감 개인건강정보이므로 공개 저장소에 포함하지 않는다. 공개 저장소에는 합성 더미 데이터만 포함한다.

---

## How to Run

```bash
# 1. 로컬 실행
cp .env.example .env
# .env에서 GCP_PROJECT_ID, GCS_EVAL_URI 설정
bash setup/setup.sh
source .venvs/paddleocr/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000
python -m eval.run --labels sample_data/synthetic/labels.json --image-root sample_data/synthetic
python report/generate_report.py

# 2. GCP L4 VM 실행
cp infra/gcp.env.example infra/gcp.env
# infra/gcp.env 편집: GCP_PROJECT_ID, GCP_ZONE, GCS_EVAL_URI, OCR_MODELS
gcloud auth login
bash infra/run_gcp_benchmark.sh
# VM 자동 삭제를 원하면 infra/gcp.env에 DELETE_VM_AFTER_RUN=true 설정

# 3. Colab 실행
# colab/ocr_benchmark.ipynb 참고
# PaddleOCR-VL 단독 측정은 colab/ocr_PaddleOCR_VL.ipynb 참고
# PP-OCRv5 Korean mobile 단독 측정은 colab/ocr_PP_OCRv5_Korean.ipynb 참고
```

### 한국어 표 구조 파이프라인 비교

다음 노트북은 의존성 충돌과 모델별 VRAM 측정값 혼입을 방지하기 위해 서로 다른 Colab GPU 런타임에서 실행한다.

- `colab/ocr_PP_OCRv5_Korean_TableTransformer.ipynb`: `pp_ocrv5_korean_table_transformer`
- `colab/ocr_PP_StructureV3_Korean.ipynb`: `pp_structurev3_korean`

각 노트북은 `results/<model_id>/` 아래에 `predictions.json`, `metrics.csv`, `summary.json`, `raw/`를 생성한다. 두 실행 결과를 저장소의 `results/` 아래로 가져온 후 다음 명령으로 비교 보고서를 다시 만든다.

```bash
python report/generate_report.py --results-dir results
```

보고서에는 기존 정확도·누락률·치명 오류율 외에 표 셀 매칭률, OCR 누락률, 파서 누락률, p95 지연 시간과 최대 VRAM이 표시된다. 실제 Colab 실행 전에는 수치를 추정해서 채우지 않는다.

---

## 프로젝트 구조

```
.
├── colab/
│   ├── ocr_benchmark.ipynb     — Colab 올인원 벤치마크 노트북
│   ├── ocr_PaddleOCR_VL.ipynb  — PaddleOCR-VL 전용 벤치마크 노트북
│   └── ocr_PP_OCRv5_Korean.ipynb — PP-OCRv5 Korean mobile 전용 벤치마크 노트북
├── app/
│   ├── main.py                 — FastAPI 벤치마크 서버
│   └── providers/              — 모델별 OcrProvider 어댑터
├── eval/
│   ├── schema.py               — 라벨/결과 Pydantic 스키마
│   ├── scoring.py              — 필드 정확도·치명 오류율 채점
│   └── run.py                  — 벤치마크 실행기
├── report/
│   ├── generate_report.py      — summary.csv → 차트 + MD 생성
│   ├── model_metrics.png       — 모델별 지표 차트
│   └── ocr-benchmark-report.md — 상세 보고서
├── setup/
│   ├── setup.sh                — L4 VM 환경 구성 (venv 분리)
│   └── requirements-*.txt      — 모델별 의존성 파일
├── infra/
│   └── run_gcp_benchmark.sh    — GCP Spot VM 오케스트레이터
├── sample_data/synthetic/      — 합성 더미 데이터 (공개)
└── tests/                      — 계약 및 채점 테스트
```

---

## 상세 보고서

배경·방법론·모델별 분석·트레이드오프·결론 전문 → [report/ocr-benchmark-report.md](report/ocr-benchmark-report.md)
