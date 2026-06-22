#!/usr/bin/env bash
set -euo pipefail

INFRA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${INFRA_DIR}/.." && pwd)"
GCP_ENV_FILE="${GCP_ENV_FILE:-${INFRA_DIR}/gcp.env}"

load_gcp_env() {
  if [[ ! -f "${GCP_ENV_FILE}" ]]; then
    echo "[infra] Missing ${GCP_ENV_FILE}. Copy infra/gcp.env.example to infra/gcp.env and edit it." >&2
    exit 1
  fi
  set -a
  # shellcheck disable=SC1090
  source "${GCP_ENV_FILE}"
  set +a

  GCP_PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID in ${GCP_ENV_FILE}}"
  GCP_ZONE="${GCP_ZONE:?Set GCP_ZONE in ${GCP_ENV_FILE}}"
  INSTANCE_NAME="${INSTANCE_NAME:?Set INSTANCE_NAME in ${GCP_ENV_FILE}}"
  GCS_EVAL_URI="${GCS_EVAL_URI:?Set GCS_EVAL_URI in ${GCP_ENV_FILE}}"
}

require_gcloud() {
  if ! command -v gcloud >/dev/null 2>&1; then
    echo "[infra] gcloud not found. Install Google Cloud SDK on this laptop first." >&2
    exit 1
  fi
}

gcloud_base() {
  gcloud --project "${GCP_PROJECT_ID}" "$@"
}

ssh_vm() {
  gcloud_base compute ssh "${INSTANCE_NAME}" --zone "${GCP_ZONE}" --quiet --command "$1"
}

scp_to_vm() {
  gcloud_base compute scp --zone "${GCP_ZONE}" --quiet "$1" "${INSTANCE_NAME}:$2"
}

scp_from_vm() {
  gcloud_base compute scp --zone "${GCP_ZONE}" --quiet --recurse "${INSTANCE_NAME}:$1" "$2"
}

wait_for_ssh() {
  echo "[infra] Waiting for SSH on ${INSTANCE_NAME}"
  for _ in $(seq 1 30); do
    if ssh_vm "echo ssh-ready" >/dev/null 2>&1; then
      echo "[infra] SSH is ready"
      return 0
    fi
    sleep 10
  done
  echo "[infra] Timed out waiting for SSH" >&2
  exit 1
}
