#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=infra/lib.sh
source "${SCRIPT_DIR}/lib.sh"

load_gcp_env
require_gcloud

echo "[infra] Deleting VM: ${INSTANCE_NAME}"
gcloud_base compute instances delete "${INSTANCE_NAME}" --zone "${GCP_ZONE}" --quiet
