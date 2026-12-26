"""Ensure the historical analysis can be loaded without running it."""

import runpy
from pathlib import Path

import pytest
import torch


def test_posthoc_import_and_missing_inputs(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "posthoc_gradient_similarity.py"
    monkeypatch.chdir(tmp_path)
    original = (
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    )
    module = runpy.run_path(str(script))
    assert list(tmp_path.iterdir()) == []
    assert original == (
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    )

    with pytest.raises(SystemExit) as help_exit:
        module["main"](["--help"])
    assert help_exit.value.code == 0

    (tmp_path / "datasets" / "PACS").mkdir(parents=True)
    with pytest.raises(SystemExit) as exc:
        module["main"](
            [
                "--results-dir",
                str(tmp_path / "missing"),
                "--data-dir",
                str(tmp_path / "datasets"),
                "--output-dir",
                str(tmp_path / "output"),
            ]
        )
    assert exc.value.code == 2
    assert not (tmp_path / "output").exists()
