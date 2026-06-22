#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=infra/lib.sh
source "${SCRIPT_DIR}/lib.sh"

load_gcp_env
require_gcloud

MACHINE_TYPE="${MACHINE_TYPE:-g2-standard-4}"
BOOT_DISK_SIZE="${BOOT_DISK_SIZE:-100GB}"
DLVM_IMAGE_PROJECT="${DLVM_IMAGE_PROJECT:-deeplearning-platform-release}"
DLVM_IMAGE_FAMILY="${DLVM_IMAGE_FAMILY:-auto}"
DLVM_IMAGE_FAMILY_CANDIDATES="${DLVM_IMAGE_FAMILY_CANDIDATES:-common-cu124,common-cu123,common-cu121,common-cu118,pytorch-latest-gpu,pytorch-latest-cu124,pytorch-latest-cu121,pytorch-latest-cu118,tf-latest-gpu,tf-latest-cu121}"
VM_SERVICE_ACCOUNT="${VM_SERVICE_ACCOUNT:-}"

if gcloud_base compute instances describe "${INSTANCE_NAME}" --zone "${GCP_ZONE}" >/dev/null 2>&1; then
  echo "[infra] VM already exists: ${INSTANCE_NAME}"
  wait_for_ssh
  exit 0
fi

image_family_exists() {
  local family="$1"
  gcloud compute images describe-from-family "${family}" \
    --project "${DLVM_IMAGE_PROJECT}" \
    --format "value(name)" >/dev/null 2>&1
}

discover_image_family() {
  gcloud compute images list \
    --project "${DLVM_IMAGE_PROJECT}" \
    --no-standard-images \
    --show-deprecated \
    --filter "family:*" \
    --format "value(family)" |
    awk 'NF && !seen[$0]++' |
    grep -Ei '^(pytorch|common|tf).*((gpu)|(cu[0-9]+)|(cuda))' |
    grep -Eiv '(cpu|experimental|debian-9|debian-10|arm)' |
    head -n 1
}

resolve_image_family() {
  if [[ "${DLVM_IMAGE_FAMILY}" != "auto" ]]; then
    if image_family_exists "${DLVM_IMAGE_FAMILY}"; then
      echo "${DLVM_IMAGE_FAMILY}"
      return 0
    fi
    echo "[infra] DLVM image family not found: ${DLVM_IMAGE_FAMILY}" >&2
  fi

  IFS=',' read -ra candidates <<< "${DLVM_IMAGE_FAMILY_CANDIDATES}"
  for family in "${candidates[@]}"; do
    family="$(echo "${family}" | xargs)"
    if [[ -z "${family}" ]]; then
      continue
    fi
    if image_family_exists "${family}"; then
      echo "${family}"
      return 0
    fi
  done

  discovered_family="$(discover_image_family || true)"
  if [[ -n "${discovered_family}" ]] && image_family_exists "${discovered_family}"; then
    echo "${discovered_family}"
    return 0
  fi

  echo "[infra] No usable Deep Learning VM image family found in project ${DLVM_IMAGE_PROJECT}." >&2
  echo "[infra] Check available families with:" >&2
  echo "[infra]   gcloud compute images list --project ${DLVM_IMAGE_PROJECT} --no-standard-images" >&2
  exit 1
}

RESOLVED_IMAGE_FAMILY="$(resolve_image_family)"
echo "[infra] Using image family: ${RESOLVED_IMAGE_FAMILY}"

echo "[infra] Creating Spot L4 VM: ${INSTANCE_NAME}"
if [[ -n "${VM_SERVICE_ACCOUNT}" ]]; then
  gcloud_base compute instances create "${INSTANCE_NAME}" \
    --zone "${GCP_ZONE}" \
    --machine-type "${MACHINE_TYPE}" \
    --provisioning-model SPOT \
    --instance-termination-action STOP \
    --maintenance-policy TERMINATE \
    --image-project "${DLVM_IMAGE_PROJECT}" \
    --image-family "${RESOLVED_IMAGE_FAMILY}" \
    --boot-disk-size "${BOOT_DISK_SIZE}" \
    --boot-disk-type pd-balanced \
    --scopes "https://www.googleapis.com/auth/cloud-platform" \
    --metadata "install-nvidia-driver=True" \
    --service-account "${VM_SERVICE_ACCOUNT}"
else
  gcloud_base compute instances create "${INSTANCE_NAME}" \
    --zone "${GCP_ZONE}" \
    --machine-type "${MACHINE_TYPE}" \
    --provisioning-model SPOT \
    --instance-termination-action STOP \
    --maintenance-policy TERMINATE \
    --image-project "${DLVM_IMAGE_PROJECT}" \
    --image-family "${RESOLVED_IMAGE_FAMILY}" \
    --boot-disk-size "${BOOT_DISK_SIZE}" \
    --boot-disk-type pd-balanced \
    --scopes "https://www.googleapis.com/auth/cloud-platform" \
    --metadata "install-nvidia-driver=True"
fi

wait_for_ssh
