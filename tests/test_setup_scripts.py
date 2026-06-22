from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_setup_runs_gcp_auth_check_before_gcs_sync():
    setup_sh = (ROOT / "setup" / "setup.sh").read_text(encoding="utf-8")

    auth_check_index = setup_sh.index("setup/gcp_auth_check.sh")
    sync_index = setup_sh.index("gsutil -m rsync")

    assert auth_check_index < sync_index


def test_gcp_auth_check_documents_adc_and_vm_service_account_paths():
    auth_check = (ROOT / "setup" / "gcp_auth_check.sh").read_text(encoding="utf-8")

    assert "GOOGLE_APPLICATION_CREDENTIALS" in auth_check
    assert "gcloud auth application-default login" in auth_check
    assert "metadata.google.internal" in auth_check
    assert "gsutil ls" in auth_check
