import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))


@pytest.fixture(scope="session")
def synthetic_project(tmp_path_factory):
    """A throwaway project dir with synthetic raw data and a small-model config."""
    import synthetic

    root = tmp_path_factory.mktemp("proj")
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg["paths"] = {"raw_dir": str(root / "raw"), "db_path": str(root / "flood.duckdb"),
                    "models_dir": str(root / "models"), "outputs_dir": str(root / "outputs")}
    cfg["batching"]["batch_rows"] = 1500          # force several batches
    for m in ("pd_model", "lgd_model"):
        cfg[m].update(trees_per_batch=4, min_trees=24, min_samples_leaf=10)
    cfg["shap"]["sample_rows"] = 300
    cfg["n_jobs"] = 2
    cfg["features"]["use_history"] = True   # exercise the history path (relativities) too
    (root / "config.yaml").write_text(yaml.safe_dump(cfg))
    synthetic.make(root / "raw")
    return root
