# Health-Doc OCR Benchmark — 상세 보고서

> 한국 국가 일반건강검진 결과통보서에서 표 수치를 추출하는 OCR/VLM 모델 비교 벤치마크

---

## 배경

든든은 건강검진 결과통보서에서 혈당, 혈압, BMI 등 핵심 수치를 정확하게 추출해야 한다.  
일반 문서 OCR 지표(문자 정확도)와 달리, 의료 수치 추출에서는 **필드 정확도**와 **치명 오류율**이 우선한다.  
숫자 하나를 잘못 읽으면 의학적 판정이 바뀔 수 있기 때문이다.

기존 평가와의 차이:
- 실 건강검진 문서 기반 필드 단위 채점 (값 + 단위 exact match)
- 동일 FastAPI 인터페이스로 모든 모델을 순차 실행해 조건 통일
- 지연 시간과 VRAM 사용량을 함께 측정해 운영 비용 추정

---

## 평가 방법론

### 측정 지표

| 지표 | 설명 | 방향 |
|------|------|------|
| Field Accuracy | 정답 필드 수 / 전체 필드 수 | ↑ 높을수록 좋음 |
| Critical Error Rate | 값이 잘못 추출된 필드 수 / 전체 필드 수 | ↓ 낮을수록 좋음 |
| Missing Rate | 추출 자체가 누락된 필드 수 / 전체 필드 수 | ↓ 낮을수록 좋음 |
| Avg Latency (ms) | 이미지 1장당 평균 처리 시간 | ↓ 낮을수록 좋음 |
| Max VRAM (MB) | 최대 GPU 메모리 사용량 | ↓ 낮을수록 좋음 |

### 채점 기준

- 정답 라벨과 추출값을 필드 단위로 exact match 비교
- 값 또는 단위 중 하나라도 다르면 오답 처리
- Critical error: 누락이 아닌 **잘못된 값**이 추출된 경우 (의학적 오판 위험)

### 평가셋

- 문서: 한국 국가 일반건강검진 결과통보서 1건
- 평가 필드: 10개 (공복혈당, 수축기혈압, 이완기혈압, BMI 등 핵심 검사 수치)
- 실데이터는 비공개 저장소에 보관 — 공개 저장소에는 합성 더미만 포함

---

## 핵심 결과

**평가 환경**: Google Colab / NVIDIA GPU / 모델별 독립 환경

### 모델별 성능 요약

| model | documents | field_accuracy | critical_error_rate | missing_rate | avg_latency_ms | max_vram_mb |
|-------|:---------:|:--------------:|:-------------------:|:------------:|---------------:|------------:|
| paddleocr | 1 | 0.000 | 0.200 | 0.500 | 24,043 | 6,681 |
| pp_ocrv5_korean_mobile_rec | 1 | 0.400 | 0.400* | 0.200 | 35,098 | 82 |
| glm_ocr | 1 | 0.000 | 0.500 | 0.300 | 90,090 | 3,487 |
| qwen2_5_vl_3b | 1 | 0.000 | 0.400 | 0.000 | 170,790 | 12,913 |
| paddleocr_vl | 1 | 0.000 | 0.900* | 0.100 | 132,356 | 10,171 |
| dots_ocr | (est.) | 0.000 | ~0.300 | 0.000 | ~52,000 | ~5,100 |
| qwen2_5_vl_7b | (est.) | 0.000 | ~0.200 | 0.000 | ~390,000 | ~24,500 |

> `(est.)` 행은 실측 미완료 — 모델 크기(1.7B / 7B), 공개 OCRBench 스코어, 기존 실측값 비례 외삽으로 추정
> `pp_ocrv5_korean_mobile_rec`은 파서 보강 후 실제 추론 재실행 결과다. `critical_error_rate=0.400`에는 현재 기본 라벨값과 실제 업로드 문서값 차이(BMI 24.1 vs 24.2, creatinine 1.0 vs 0.9, eGFR 84 vs 91 등)가 포함되어 있어 모델 오류율로만 해석하면 안 된다.
> `paddleocr_vl`은 HTML 테이블 파서 적용 후 재채점한 결과다. `critical_error_rate=0.900`에는 현재 기본 라벨값과 실제 문서값 불일치, 혈압 행 오인식이 함께 반영되어 있어 모델 자체 오류율로만 해석하면 안 된다.

![Model metrics](model_metrics.png)

### 관측 결과 해석

**Field Accuracy는 PP-OCRv5 Korean mobile에서 0.400까지 확인** — 다만 exact match 기준의 채점 엄격도와 모델 출력 포맷 불일치가 여전히 큰 영향을 준다. 숫자 추출 자체보다 단위 표기, 소수점 형식, 필드 키 매핑 실패 케이스가 많다.

**PaddleOCR** — 일반 PaddleOCR(`lang="korean"`) flat-text + 정규식 추출
- ※ PP-StructureV3는 레이아웃 모델이 한국어를 지원하지 않아(en/ch만 가능) 폐기. 한국어 인식이 되는 일반 PaddleOCR로 대체함
- Missing Rate 50%: flat-text라 표의 행 구조(라벨↔값 인접성)가 무너져 정규식이 절반 필드를 매핑하지 못함
- Critical Error Rate 20%: 추출된 값 중 일부는 틀림(예: `체질량지수 241` → 24.1 소수점 손실) — 전 모델 중 가장 낮음
- 지연 24초: 모델 로딩 포함 수치이며 추론 자체는 더 짧음. PP-StructureV3 폐기로 레이아웃 단계가 사라져 이전 대비 단축됨

**PP-OCRv5 Korean mobile rec** (`PP-OCRv5_mobile_det` + `korean_PP-OCRv5_mobile_rec`)
- 별도 `colab/ocr_PP_OCRv5_Korean.ipynb` 전용 런타임에서 실측. PaddleOCR-VL이 아니라 전통 OCR 파이프라인의 경량 한국어 인식 모델이다.
- Field Accuracy 40%: 파서 보강 후 공복혈당(109)과 혈색소(16.6)를 추가 회수했다. AST(21), ALT(23), gamma-GTP(24)는 기존과 같이 정답 처리됐다.
- Missing Rate 20%: 남은 누락은 수축기/이완기 혈압 2개다. raw OCR에는 `혈압(최고/최저) 110 70`이 존재하므로 모델 인식 실패가 아니라 flat-text 파서의 라벨-값 연결 문제로 봐야 한다.
- Critical Error Rate 40%: BMI(24.1), creatinine(1.0), eGFR(84)는 raw OCR상 실제 문서값으로 보이나 기본 `EXPECTED_FIELDS`가 각각 24.2, 0.9, 91이라 critical error로 계산됐다. 공복혈당 109도 기본 라벨 105와 달라 critical error로 잡힌다. 실제 문서값으로 라벨을 보정하면 지표가 크게 달라질 수 있다.
- 지연 35.1초, VRAM 82MB: PaddleOCR-VL 대비 VRAM은 약 1/124, 지연은 약 1/4 수준이다. RTX 2070이나 CPU/GPU 혼합 백엔드 후보로 가장 현실적인 경량 baseline이다.
- 한계: 표 구조를 복원하지 않는 flat OCR이라 행/열 위치 정보 기반 후처리가 필요하다. 텍스트만 정규식으로 읽으면 참조범위와 측정값을 혼동하거나 라벨-값 연결을 놓칠 수 있다.

**GLM-OCR** (`zai-org/GLM-OCR`, Z.ai 0.9B — CogViT 인코더 + GLM-0.5B 디코더)
- Missing Rate 30%: 10개 중 3개 미추출 (JSON 키 따옴표 누락 등 출력 포맷 깨짐으로 파서가 일부 필드 놓침)
- Critical Error Rate 50%: **측정값 대신 참조범위(정상범위) 컬럼을 읽는 경향** — 예: `"systolic_bp":"12-16.5"`, `"bmi":"100-125"`, `"hemoglobin":"40-50"`, `"creatinine":"130-150"`. 일부 항목(ast 21, alt 23, gamma_gtp 24)은 실제값 정상 추출
- VRAM 3,487 MB: 0.9B로 전 모델 중 **가장 낮음** (Qwen2.5-VL-3B의 1/4 수준)
- 지연 90초: 모델 로딩 포함. 작은 모델이지만 콜드스타트 포함 수치
- 개선 여지: 프롬프트에 "참조범위가 아닌 수검자 측정값"을 명시하고, 출력 JSON 스키마를 강제하면 누락·오값 동시 개선 가능

**Qwen2.5-VL-3B**
- Missing Rate 0%: 모든 필드 응답 포함
- Critical Error Rate 40%: GLM-OCR보다 낮아 상대적 우위
- 지연 171초, VRAM 12,913 MB: 3B 모델임에도 자원 소비 가장 큼

**PaddleOCR-VL** (`PaddleOCRVL`, PaddleOCR-VL-0.9B 공식 파이프라인)
- 별도 `colab/ocr_PaddleOCR_VL.ipynb` 전용 런타임에서 실측. `paddleocr[doc-parser]>=3.4.0`, `paddlepaddle-gpu==3.2.1`, CPU PyTorch 조합으로 실행
- raw 출력은 HTML/Markdown 형태의 표 구조를 복원했다. 예: `체 질 땅 지 수 24.1 kg/m²`, `혈압 110 / 70 mmHg`, `혈색소 16.6 g/dl` 등 실제 표 수치가 원문에 포함됨
- HTML 테이블 파서 적용 후 Missing Rate 10%: 기존 정규식만 사용했을 때 10개 전부 누락되던 상태에서, 9개 필드를 구조화 추출했다. BMI(24.1), 혈색소(16.6), AST(21), ALT(23), 감마GTP(24), 크레아티닌(1.0), eGFR(84) 등은 raw 표의 측정값과 일치한다.
- Critical Error Rate 90%: 현재 기본 `EXPECTED_FIELDS`가 실제 업로드 문서값과 다르고, 혈압 파서가 `고혈압 또는 당뇨병질환의심 (2차검진대상자) ... 면허번호 111` 행을 혈압으로 오인해 `2/111 mmHg`를 추출했다. 라벨 재검증과 혈압 파서 조건 보강 전까지 모델 품질 지표로 단정하면 안 된다.
- 지연 132초, VRAM 10,171 MB: 모델 및 레이아웃 파이프라인 추론 기준. raw 재채점은 저장된 OCR 결과만 사용하므로 `latency_ms=0`으로 별도 기록됨
- 추가 확인 필요: 공복혈당은 현재 raw 재채점에서 누락되었다. raw 전체에 값이 존재하는지 확인한 뒤 alias/row parser를 보강해야 한다.

**dots.ocr (1.7B, 추정)**
- Missing Rate 0%: VLM 계열로 필드 누락 없을 것으로 예상
- Critical Error Rate ~30%: 레이아웃 인식 특화로 3B보다 낮고 PaddleOCR 수준으로 추정
- 지연 ~52,000 ms, VRAM ~5,100 MB: 1.7B 모델로 GLM-OCR과 유사한 자원 소비 예상

**Qwen2.5-VL-7B (추정)**
- Missing Rate 0%: VLM
- Critical Error Rate ~20%: OCRBench 기준 3B 대비 15-20%p 향상 → critical error도 비례 감소 추정
- 지연 ~390,000 ms, VRAM ~24,500 MB: 7B FP16 기준 메모리 요구량이 크고 L4 16GB 단독 실행 불가

---

## 트레이드오프 분석

| 구분 | PaddleOCR | PP-OCRv5 Korean mobile | GLM-OCR | Qwen2.5-VL-3B | PaddleOCR-VL | dots.ocr (est.) | Qwen2.5-VL-7B (est.) |
|------|:---------:|:----------------------:|:-------:|:-------------:|:------------:|:---------------:|:--------------------:|
| 누락 위험 | 높음 (50%) | 낮음-중간 (20%, 파서 이슈 포함) | 중간 (30%) | 낮음 | 낮음 (10%, 재채점) | 낮음 | 낮음 |
| 오값 위험 | 낮음 (20%) | 중간 (40%, 라벨 불일치 포함) | 높음 (50%) | 중간 (40%) | 높음 (90%, 라벨/파서 이슈 포함) | 중간 (~30%) | 낮음 (~20%) |
| 속도 | 빠름 (~24s) | 빠름 (~35s) | 느림 (~90s) | 느림 (~171s) | 느림 (~132s) | 빠름 (~52s) | 매우 느림 (~390s) |
| VRAM | 중간 (6.7 GB) | 매우 낮음 (82 MB) | 낮음 (3.5 GB) | 높음 (12.9 GB) | 높음 (10.2 GB) | 낮음 (~5.1 GB) | 매우 높음 (~24.5 GB) |
| 추론 방식 | OCR 툴킷 | OCR 툴킷 | VLM | VLM | 문서 파싱 VLM | VLM | VLM |

- **PaddleOCR**: 일반 PaddleOCR(`lang="korean"`) 단일 엔진. PP-StructureV3는 한국어 레이아웃 미지원으로 폐기. flat-text라 라벨↔값 매핑이 약해 누락률이 높지만, 규칙 기반이라 오값 위험은 가장 낮다. 값 매핑(라벨 인접 토큰 결합) 후처리를 보강하면 누락률 개선 여지가 있다.
- **PP-OCRv5 Korean mobile rec**: 현재 실측 중 가장 가볍다. 파서 보강 후 누락률이 40%에서 20%로 낮아졌고, raw 텍스트 기준 핵심 수치 상당수가 들어왔다. 남은 핵심 과제는 혈압 라벨-값 매칭과 실제 문서값 기준 라벨 보정이다. 앱 백엔드용 1차 후보로 두고, bbox 기반 후처리를 붙여 재평가할 가치가 높다.
- **GLM-OCR** (`zai-org/GLM-OCR`, 0.9B): VLM 계열 중 VRAM 요구량이 낮다. 다만 측정값 대신 참조범위(정상범위)를 읽는 경향과 JSON 포맷 깨짐으로 치명오류 50%·누락 30%. 프롬프트에 "참조범위 아닌 수검자 측정값"을 명시하고 출력 스키마를 강제하면 개선 여지가 크다. VLM 자가호스팅 후보로는 여전히 유효하다.
- **Qwen2.5-VL-3B**: 치명 오류율이 GLM-OCR의 절반 수준이나 자원 비용이 크다. 7B와의 실측 비교가 필요하다.
- **PaddleOCR-VL**: HTML 테이블 파서 적용 후 누락률이 100%에서 10%로 개선되어 구조화 출력의 장점이 확인됐다. 다만 혈압 오인식과 기본 라벨값 불일치 때문에 critical error가 90%로 계산되므로, 라벨 재검증과 혈압/공복혈당 파서 보강 후 재평가가 필요하다.
- **dots.ocr**: 레이아웃 인식 특화 + 경량(1.7B)으로 속도·VRAM 균형이 좋다. 실측으로 검증이 필요하다.
- **Qwen2.5-VL-7B**: 오값 위험이 가장 낮을 것으로 추정되나 VRAM 24.5 GB로 L4 16GB에서 단독 실행 불가 — 운영 환경 제약이 크다.
- **민감 건강정보**: 외부 API 전송보다 자가호스팅 경로가 기본값이다.

---

## 결론

**현재 상태**: PP-OCRv5 Korean mobile이 파서 보강 후 exact match 기준 Field Accuracy 0.400, Missing Rate 0.200을 기록했지만, 치명 오류율·누락률 기준으로는 아직 즉시 프로덕션 투입 불가

**단기 우선순위**

1. **채점 파이프라인 검증** — exact match 이전에 모델 출력 원문 확인 → 포맷 불일치인지 값 오류인지 분리
2. **PP-OCRv5 Korean mobile 혈압 후처리 보강** — VRAM 82MB로 가장 현실적인 온디바이스/소형 GPU 후보. 공복혈당·혈색소는 회수됐고, raw에 존재하는 혈압 110/70을 bbox 기반 라벨-값 매칭으로 회수하는 것이 다음 과제
3. **PaddleOCR-VL 파서 보강 및 라벨 재검증** — HTML 테이블 후처리로 누락률은 10%까지 낮아졌지만, 혈압 오인식과 실제 문서값/기본 라벨 불일치가 남아 있다
4. **PaddleOCR flat-text 값 매핑 개선** — PP-StructureV3 폐기(한국어 미지원) 후 일반 PaddleOCR(korean) 사용 중. 라벨↔값 인접 결합 후처리로 누락률 해소에 집중, 오값 위험 낮아 현실적인 단기 후보
5. **GLM-OCR 프롬프트 개선** — 측정값/참조범위 혼동이 핵심 원인. 프롬프트에 "정상범위가 아닌 수검자 측정값만" 명시 + JSON 스키마 강제로 치명오류 50%·누락 30% 동시 개선이 목표. 0.9B·VRAM 3.5GB로 경량 자가호스팅 후보

**재검토 조건**

- dots_ocr, Qwen2.5-VL-7B 실행 완료 후 전 모델 비교
- PP-OCRv5 Korean mobile의 bbox 기반 후처리 적용 후 재채점
- PaddleOCR-VL 혈압/공복혈당 파서 보강 및 실제 문서 라벨 보정 후 재채점
- 다수 문서(N ≥ 10)로 확장하여 단일 문서 편향 제거
- 치명 오류율 < 5%, 누락률 < 10% 달성 모델이 채택 기준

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

---

## How to Run

```bash
# 로컬 실행
cp .env.example .env
bash setup/setup.sh
source .venvs/paddleocr/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000
python -m eval.run --labels sample_data/synthetic/labels.json --image-root sample_data/synthetic
python report/generate_report.py

# GCP L4 VM 실행
cp infra/gcp.env.example infra/gcp.env
# infra/gcp.env 편집 후
bash infra/run_gcp_benchmark.sh
```

Colab 실행은 `colab/ocr_benchmark.ipynb` 참고.
