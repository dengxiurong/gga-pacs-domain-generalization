"""CPU integration test with generated images, not formal PACS results."""

import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from torch import nn

from domainbed import evaluator, networks, trainer
from domainbed.datasets.datasets import PACS
from domainbed.lib.writers import Writer


class TinyImageFeaturizer(nn.Module):
    """Small network with the stage names expected by extended GGA."""

    n_outputs = 4

    def __init__(self, *args):
        super().__init__()
        self.network = nn.Sequential()
        self.network.add_module("conv1", nn.Linear(3, 4))
        for name in ("bn1", "layer1", "layer2", "layer3", "layer4"):
            self.network.add_module(name, nn.Linear(4, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x.mean(dim=(2, 3)))


class SmokeHparams(dict):
    """Support the attribute used by the existing trainer."""

    @property
    def indomain_test(self) -> float:
        return self["indomain_test"]


class NoopWriter(Writer):
    """Avoid external monitoring services during the test."""

    def add_scalars(self, tag_scalar_dic, global_step):
        pass


def test_v4_training_pipeline(tmp_path: Path, monkeypatch):
    """Exercise image loading, splitting, GGA, evaluation and JSONL output."""
    data_dir = tmp_path / "datasets"
    for env_index, env in enumerate(("art_painting", "cartoon", "photo", "sketch")):
        for label in range(2):
            folder = data_dir / "PACS" / env / str(label)
            folder.mkdir(parents=True)
            for i in range(4):
                color = (40 + 100 * label, 30 + env_index * 40, 20 + i * 20)
                Image.new("RGB", (32, 32), color).save(folder / f"{i}.png")

    out_dir = tmp_path / "output"
    out_dir.mkdir()
    monkeypatch.setattr(PACS, "N_WORKERS", 0)
    monkeypatch.setattr(networks, "Featurizer", TinyImageFeaturizer)
    monkeypatch.setattr(trainer, "device", "cpu")
    monkeypatch.setattr(evaluator, "device", "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.manual_seed(0)

    args = SimpleNamespace(
        algorithm="ERM_GGA",
        dataset="PACS",
        data_dir=str(data_dir),
        out_dir=out_dir,
        trial_seed=0,
        seed=0,
        holdout_fraction=0.25,
        prebuild_loader=False,
        evalmode="fast",
        debug=False,
        model_save=0,
        tb_freq=1,
    )
    hparams = SmokeHparams(
        data_augmentation=True,
        val_augment=False,
        class_balanced=False,
        indomain_test=0.0,
        batch_size=2,
        test_batchsize=8,
        optimizer="sgd",
        lr=0.01,
        weight_decay=0.0,
        grad_fn="sum",
        logdir=out_dir,
        neighborhoodSize=0.01,
        na=2,
        gga_variant="v4",
        gga_budget_min=1,
        gga_budget_max=2,
        start_step=0,
        end_step=0,
        extra_search="n",
        swad=False,
    )
    summary, _ = trainer.train(
        [3], args, hparams, 2, 1, logging.getLogger(__name__), NoopWriter()
    )

    records = [
        json.loads(line)
        for line in (out_dir / "results.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in records] == [0, 1]
    for row in records:
        assert math.isfinite(row["loss"])
        assert "env3_in" in row and "env3_out" in row
        assert 0 <= row["train_out"] <= 1
        assert 0 <= row["test_target_all"] <= 1
        expected = (6 * row["test_in"] + 2 * row["test_out"]) / 8
        assert math.isclose(row["test_target_all"], expected)
    diagnostic_path = out_dir / "gga_gradient_diagnostics.jsonl"
    diagnostic = [json.loads(line) for line in diagnostic_path.read_text().splitlines()]
    assert len(diagnostic) == 1
    assert diagnostic[0]["step"] == 0
    assert diagnostic[0]["gga_candidate_count"] == 2
    assert 1 <= diagnostic[0]["gga_next_budget"] <= 2
    assert "gga_candidate_count" not in records[1]
    assert summary["last (target all)"] == records[-1]["test_target_all"]
