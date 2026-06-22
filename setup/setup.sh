#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

ENV_FILE="${ENV_FILE:-.env}"
if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

echo "[setup] Checking GPU"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[setup] nvidia-smi not found. Use a GCP Deep Learning VM image with NVIDIA drivers installed." >&2
  exit 1
fi
nvidia-smi

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_ROOT="${VENV_ROOT:-${ROOT_DIR}/.venvs}"
EVAL_DATA_DIR="${EVAL_DATA_DIR:-${ROOT_DIR}/data/eval}"
GCS_EVAL_URI="${GCS_EVAL_URI:-}"
OCR_MODELS="${OCR_MODELS:-paddleocr,glm_ocr,dots_ocr}"

mkdir -p "${VENV_ROOT}" "${EVAL_DATA_DIR}" results

create_env() {
  local name="$1"
  local requirements="$2"
  local env_path="${VENV_ROOT}/${name}"
  if [[ ! -d "${env_path}" ]]; then
    echo "[setup] Creating ${name} environment"
    "${PYTHON_BIN}" -m venv "${env_path}"
  fi
  "${env_path}/bin/python" -m pip install --upgrade pip
  "${env_path}/bin/pip" install -r "${requirements}"
}

create_env "server" "setup/requirements-server.txt"

IFS=',' read -ra MODELS <<< "${OCR_MODELS}"
for model in "${MODELS[@]}"; do
  model="$(echo "${model}" | xargs)"
  case "${model}" in
    paddleocr)
      create_env "paddleocr" "setup/requirements-paddleocr.txt"
      ;;
    glm_ocr)
      create_env "glm_ocr" "setup/requirements-glm-ocr.txt"
      ;;
    dots_ocr)
      create_env "dots_ocr" "setup/requirements-dots-ocr.txt"
      ;;
    "")
      ;;
    *)
      echo "[setup] Unknown OCR model in OCR_MODELS: ${model}" >&2
      exit 1
      ;;
  esac
done

if [[ -n "${GCS_EVAL_URI}" ]]; then
  setup/gcp_auth_check.sh
  echo "[setup] Syncing private evaluation data into EVAL_DATA_DIR"
  gsutil -m rsync -r "${GCS_EVAL_URI}" "${EVAL_DATA_DIR}"
else
  echo "[setup] GCS_EVAL_URI is empty; skipping private dataset sync."
fi

echo "[setup] Done. Start server with:"
echo "  source ${VENV_ROOT}/<model-name>/bin/activate"
echo "  uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"
