#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=infra/lib.sh
source "${SCRIPT_DIR}/lib.sh"

load_gcp_env
require_gcloud

"${SCRIPT_DIR}/create_vm.sh"
"${SCRIPT_DIR}/run_remote.sh"
"${SCRIPT_DIR}/fetch_report.sh"

if [[ "${DELETE_VM_AFTER_RUN:-false}" == "true" ]]; then
  "${SCRIPT_DIR}/destroy_vm.sh"
else
  echo "[infra] VM left running/stopped for inspection: ${INSTANCE_NAME}"
  echo "[infra] Delete it later with: bash infra/destroy_vm.sh"
fi
