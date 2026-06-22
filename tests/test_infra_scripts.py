from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_script(name: str) -> str:
    return (ROOT / "infra" / name).read_text(encoding="utf-8")


def test_create_vm_uses_l4_spot_deep_learning_vm_defaults():
    script = read_script("create_vm.sh")

    assert "g2-standard-4" in script
    assert "SPOT" in script
    assert "deeplearning-platform-release" in script
    assert "cloud-platform" in script
    assert "gcloud_base compute instances create" in script
    assert "describe-from-family" in script
    assert "DLVM_IMAGE_FAMILY_CANDIDATES" in script
    assert "gcloud compute images list" in script
    assert "discover_image_family" in script


def test_remote_runner_uploads_repo_runs_setup_models_eval_and_report():
    script = read_script("run_remote.sh")

    assert "scp_to_vm" in script
    assert "gcloud_base compute ssh" in script
    assert "setup/setup.sh" in script
    assert "uvicorn\" app.main:app" in script
    assert "bin/python\" -m eval.run" in script
    assert "report/generate_report.py" in script
    assert "OCR_MODELS" in script


def test_fetch_report_downloads_results_and_report_to_local_artifacts():
    script = read_script("fetch_report.sh")

    assert "scp_from_vm" in script
    assert "REMOTE_PROJECT_DIR}/report" in script
    assert "LOCAL_ARTIFACTS_DIR" in script


def test_run_gcp_benchmark_orchestrates_create_run_fetch_and_optional_cleanup():
    script = read_script("run_gcp_benchmark.sh")

    assert 'create_vm.sh"' in script
    assert 'run_remote.sh"' in script
    assert 'fetch_report.sh"' in script
    assert 'destroy_vm.sh"' in script
    assert "DELETE_VM_AFTER_RUN" in script
