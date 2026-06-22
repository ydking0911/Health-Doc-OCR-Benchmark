#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=infra/lib.sh
source "${SCRIPT_DIR}/lib.sh"

load_gcp_env
require_gcloud

REMOTE_PROJECT_DIR="${REMOTE_PROJECT_DIR:-Health-Doc-OCR-Benchmark}"
LOCAL_ARTIFACTS_DIR="${LOCAL_ARTIFACTS_DIR:-benchmark_artifacts}"

mkdir -p "${LOCAL_ARTIFACTS_DIR}"

echo "[infra] Downloading report and results into ${LOCAL_ARTIFACTS_DIR}"
scp_from_vm "${REMOTE_PROJECT_DIR}/report" "${LOCAL_ARTIFACTS_DIR}/"
scp_from_vm "${REMOTE_PROJECT_DIR}/results" "${LOCAL_ARTIFACTS_DIR}/"
scp_from_vm "${REMOTE_PROJECT_DIR}/logs" "${LOCAL_ARTIFACTS_DIR}/" || true

echo "[infra] Report: ${LOCAL_ARTIFACTS_DIR}/report/ocr-benchmark-report.md"
