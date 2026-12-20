import pytest

from clinicflow.pipeline import run_all


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Run the real pipeline once on the full synthetic window in a temp dir."""
    root = tmp_path_factory.mktemp("clinicflow")
    result = run_all(data_dir=root / "data", artifact_dir=root / "artifacts", report_dir=root / "reports")
    return {"root": root, "result": result}
