#!/usr/bin/env bash
set -euo pipefail

GCS_EVAL_URI="${GCS_EVAL_URI:-}"
GCP_PROJECT_ID="${GCP_PROJECT_ID:-}"
GOOGLE_APPLICATION_CREDENTIALS="${GOOGLE_APPLICATION_CREDENTIALS:-}"

if [[ -z "${GCS_EVAL_URI}" ]]; then
  echo "[gcp] GCS_EVAL_URI is empty; skipping GCP auth check."
  exit 0
fi

if ! command -v gcloud >/dev/null 2>&1; then
  echo "[gcp] gcloud not found. Install Google Cloud SDK or use a GCP Deep Learning VM image." >&2
  exit 1
fi

if ! command -v gsutil >/dev/null 2>&1; then
  echo "[gcp] gsutil not found. Install Google Cloud SDK with gsutil." >&2
  exit 1
fi

if [[ -n "${GCP_PROJECT_ID}" ]]; then
  echo "[gcp] Setting active project: ${GCP_PROJECT_ID}"
  gcloud config set project "${GCP_PROJECT_ID}" >/dev/null
fi

echo "[gcp] Checking authentication"
if [[ -n "${GOOGLE_APPLICATION_CREDENTIALS}" ]]; then
  if [[ ! -f "${GOOGLE_APPLICATION_CREDENTIALS}" ]]; then
    echo "[gcp] GOOGLE_APPLICATION_CREDENTIALS points to a missing file." >&2
    exit 1
  fi
  echo "[gcp] Using GOOGLE_APPLICATION_CREDENTIALS. Prefer VM service account for production."
elif curl -fsS --max-time 2 -H "Metadata-Flavor: Google" \
  "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/email" >/tmp/ocr_benchmark_sa_email 2>/dev/null; then
  echo "[gcp] Using VM service account: $(cat /tmp/ocr_benchmark_sa_email)"
else
  echo "[gcp] No VM service account metadata detected."
  echo "[gcp] For local/dev use, run: gcloud auth application-default login" >&2
  if ! gcloud auth application-default print-access-token >/dev/null 2>&1; then
    echo "[gcp] Application Default Credentials are not configured." >&2
    exit 1
  fi
fi

echo "[gcp] Verifying GCS access without printing private object names"
if ! gsutil ls "${GCS_EVAL_URI}" >/dev/null; then
  echo "[gcp] Cannot access ${GCS_EVAL_URI}." >&2
  echo "[gcp] Grant the VM service account Storage Object Viewer on the private bucket." >&2
  exit 1
fi

echo "[gcp] GCS access verified."
