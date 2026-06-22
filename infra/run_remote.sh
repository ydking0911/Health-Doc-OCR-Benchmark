#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=infra/lib.sh
source "${SCRIPT_DIR}/lib.sh"

load_gcp_env
require_gcloud
wait_for_ssh

REMOTE_PROJECT_DIR="${REMOTE_PROJECT_DIR:-Health-Doc-OCR-Benchmark}"
LOCAL_ARCHIVE="/tmp/ocr-benchmark-src-${USER:-local}.tar.gz"
REMOTE_ARCHIVE="/tmp/ocr-benchmark-src.tar.gz"
OCR_MODELS="${OCR_MODELS:-paddleocr}"
PORT="${PORT:-8000}"
VENV_ROOT="${VENV_ROOT:-.venvs}"
RESULTS_DIR="${RESULTS_DIR:-results}"
EVAL_DATA_DIR="${EVAL_DATA_DIR:-/mnt/ocr-benchmark/eval}"
EVAL_LABELS="${EVAL_LABELS:-/mnt/ocr-benchmark/eval/labels.json}"
EVAL_IMAGE_ROOT="${EVAL_IMAGE_ROOT:-/mnt/ocr-benchmark/eval/images}"

echo "[infra] Packaging repository"
tar \
  --exclude ".git" \
  --exclude ".venvs" \
  --exclude ".env" \
  --exclude "data" \
  --exclude "results" \
  --exclude "benchmark_artifacts" \
  -czf "${LOCAL_ARCHIVE}" \
  -C "${REPO_ROOT}" .

echo "[infra] Uploading repository archive"
ssh_vm "rm -rf ${REMOTE_PROJECT_DIR} && mkdir -p ${REMOTE_PROJECT_DIR}"
scp_to_vm "${LOCAL_ARCHIVE}" "${REMOTE_ARCHIVE}"
ssh_vm "tar -xzf ${REMOTE_ARCHIVE} -C ${REMOTE_PROJECT_DIR}"

echo "[infra] Writing remote .env"
REMOTE_ENV_CONTENT="$(cat <<EOF
GCP_PROJECT_ID=${GCP_PROJECT_ID}
GCS_EVAL_URI=${GCS_EVAL_URI}
EVAL_DATA_DIR=${EVAL_DATA_DIR}
EVAL_LABELS=${EVAL_LABELS}
EVAL_IMAGE_ROOT=${EVAL_IMAGE_ROOT}
RESULTS_DIR=${RESULTS_DIR}
OCR_SERVER_URL=http://127.0.0.1:${PORT}
OCR_PROVIDER=${OCR_PROVIDER:-paddleocr}
OCR_MODELS=${OCR_MODELS}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PADDLEOCR_LANG=${PADDLEOCR_LANG:-korean}
PADDLEOCR_MODEL_VERSION=${PADDLEOCR_MODEL_VERSION:-PP-StructureV3/PaddleOCR}
GLM_OCR_MODEL_PATH=${GLM_OCR_MODEL_PATH:-/models/glm-ocr}
DOTS_OCR_MODEL_PATH=${DOTS_OCR_MODEL_PATH:-/models/dots-ocr}
PORT=${PORT}
VENV_ROOT=${VENV_ROOT}
EOF
)"
printf "%s\n" "${REMOTE_ENV_CONTENT}" > /tmp/ocr-benchmark-remote.env
scp_to_vm "/tmp/ocr-benchmark-remote.env" "${REMOTE_PROJECT_DIR}/.env"

echo "[infra] Running remote setup and benchmark"
REMOTE_COMMAND="$(cat <<'EOF'
set -euo pipefail
cd "${REMOTE_PROJECT_DIR}"
bash setup/setup.sh
mkdir -p logs

IFS=',' read -ra MODELS <<< "${OCR_MODELS}"
for model in "${MODELS[@]}"; do
  model="$(echo "${model}" | xargs)"
  if [[ -z "${model}" ]]; then
    continue
  fi

  echo "[remote] Running model: ${model}"
  export OCR_PROVIDER="${model}"
  export OCR_MODELS="${model}"
  "${VENV_ROOT}/${model}/bin/uvicorn" app.main:app --host 127.0.0.1 --port "${PORT}" > "logs/${model}.server.log" 2>&1 &
  server_pid="$!"

  cleanup_server() {
    if kill -0 "${server_pid}" >/dev/null 2>&1; then
      kill "${server_pid}" >/dev/null 2>&1 || true
      wait "${server_pid}" >/dev/null 2>&1 || true
    fi
  }
  trap cleanup_server EXIT

  for _ in $(seq 1 60); do
    if curl -fsS "http://127.0.0.1:${PORT}/healthz" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done

  curl -fsS "http://127.0.0.1:${PORT}/healthz" >/dev/null
  "${VENV_ROOT}/${model}/bin/python" -m eval.run \
    --labels "${EVAL_LABELS}" \
    --image-root "${EVAL_IMAGE_ROOT}" \
    --server-url "http://127.0.0.1:${PORT}" \
    --models "${model}" \
    --results-dir "${RESULTS_DIR}"

  cleanup_server
  trap - EXIT
done

"${VENV_ROOT}/server/bin/python" report/generate_report.py \
  --summary "${RESULTS_DIR}/summary.csv" \
  --output report/ocr-benchmark-report.md \
  --chart report/model_metrics.png
EOF
)"

gcloud_base compute ssh "${INSTANCE_NAME}" \
  --zone "${GCP_ZONE}" \
  --quiet \
  --command "REMOTE_PROJECT_DIR='${REMOTE_PROJECT_DIR}' OCR_MODELS='${OCR_MODELS}' PORT='${PORT}' VENV_ROOT='${VENV_ROOT}' EVAL_LABELS='${EVAL_LABELS}' EVAL_IMAGE_ROOT='${EVAL_IMAGE_ROOT}' RESULTS_DIR='${RESULTS_DIR}' bash -lc $(printf '%q' "${REMOTE_COMMAND}")"
