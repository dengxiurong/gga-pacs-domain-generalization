import pytest
import torch
from torch import nn

from domainbed import evaluator, networks
from domainbed.algorithms import ERM_GGA
from domainbed.algorithms.gga_extended import ERM_GGA_Extended
from domainbed.datasets import split_dataset
from domainbed.lib.misc import SplitIterator


class TinyFeaturizer(nn.Module):
    n_outputs = 4

    def __init__(self, *args):
        super().__init__()
        self.network = nn.Sequential()
        for name in ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4"):
            self.network.add_module(name, nn.Linear(4, 4))

    def forward(self, x):
        return self.network(x)


def make_model(monkeypatch, variant, **options):
    monkeypatch.setattr(networks, "Featurizer", TinyFeaturizer)
    hparams = {
        "optimizer": "sgd",
        "lr": 0.01,
        "weight_decay": 0.0,
        "grad_fn": "sum",
        "logdir": ".",
        "test_env": "te_toy",
        "neighborhoodSize": 0.01,
        "na": 3,
        "gga_variant": variant,
        "gga_budget_min": 1,
        "gga_budget_max": 3,
        **options,
    }
    return ERM_GGA_Extended((4,), 2, 2, hparams)


def test_split_disjoint_and_reproducible():
    data = list(range(50))
    val, train = split_dataset(data, 10, seed=7)
    val_again, train_again = split_dataset(data, 10, seed=7)
    assert len(val) == 10
    assert len(train) == 40
    assert set(val.keys).isdisjoint(train.keys)
    assert set(val.keys) | set(train.keys) == set(range(50))
    assert val.keys == val_again.keys
    assert train.keys == train_again.keys
    assert list(SplitIterator([1]).train([0, 1, 2, 3])) == [0, 2, 3]


def test_similarity_two_domains_and_zero_norm(monkeypatch):
    model = make_model(monkeypatch, "completion")
    a = torch.tensor([1.0, 0.0])
    for b, expected in (
        (a, 1.0),
        (-a, -1.0),
        (torch.tensor([0.0, 1.0]), 0.0),
        (torch.zeros_like(a), 0.0),
    ):
        minimum, mean = model.calculate_similarity_summary([a, b])
        assert minimum.item() == pytest.approx(expected)
        assert mean.item() == pytest.approx(expected)


@pytest.mark.parametrize("variant", ["completion", "v4"])
def test_search_budget_and_gradients(monkeypatch, variant):
    torch.manual_seed(9)
    model = make_model(monkeypatch, variant)
    assert isinstance(model, ERM_GGA)
    x = [torch.randn(3, 4), torch.randn(3, 4)]
    y = [torch.tensor([0, 1, 0]), torch.tensor([1, 0, 1])]
    assert model.predict(x[0]).shape == (3, 2)
    before = [p.detach().clone() for p in model.parameters()]
    result = model.update_simulated_annealing(x, y)
    assert result["gga_candidate_count"] == 3
    assert 0 <= result["gga_accepted_count"] <= 3
    assert result["gga_accept_rate"] == pytest.approx(result["gga_accepted_count"] / 3)
    assert result["gga_search_gain_min"] >= -1e-7
    assert torch.isfinite(torch.tensor(result["loss"]))
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, model.parameters(), strict=True)
    )
    if variant == "v4":
        assert 1 <= result["gga_next_budget"] <= 3
        second = model.update_simulated_annealing(x, y)
        assert second["gga_candidate_count"] == result["gga_next_budget"]
    else:
        assert "gga_next_budget" not in result
        assert model.update_simulated_annealing(x, y)["gga_candidate_count"] == 3


def test_fixed_budget_matches_completion(monkeypatch):
    torch.manual_seed(17)
    fixed = make_model(monkeypatch, "v4", gga_budget_min=3, gga_budget_max=3)
    torch.manual_seed(17)
    completion = make_model(monkeypatch, "completion")
    x = [torch.randn(3, 4), torch.randn(3, 4)]
    y = [torch.tensor([0, 1, 0]), torch.tensor([1, 0, 1])]
    torch.manual_seed(19)
    a = fixed.update_simulated_annealing(x, y)
    torch.manual_seed(19)
    b = completion.update_simulated_annealing(x, y)
    assert a["gga_next_budget"] == 3
    assert a["gga_search_gain_min"] == pytest.approx(b["gga_search_gain_min"])
    for p, q in zip(fixed.parameters(), completion.parameters(), strict=True):
        assert torch.equal(p, q)


def test_mean_and_layerwise_search(monkeypatch):
    model = make_model(
        monkeypatch,
        "completion",
        gga_similarity_target="mean",
        gga_perturbation_mode="layerwise",
    )
    x = [torch.randn(3, 4), torch.randn(3, 4)]
    y = [torch.tensor([0, 1, 0]), torch.tensor([1, 0, 1])]
    result = model.update_simulated_annealing(x, y)
    assert result["gga_search_gain_mean"] >= -1e-7
    scales = [
        value for name, value in result.items() if name.startswith("gga_layer_scale_")
    ]
    assert len(scales) == 5
    assert sum(scales) / len(scales) == pytest.approx(1.0)


@pytest.mark.parametrize("debug", [False, True])
def test_target_accuracy_weighting(monkeypatch, debug):
    def mock_accuracy(model, loader_kwargs, weights, **kwargs):
        return loader_kwargs["accuracy"], 0.0

    monkeypatch.setattr(evaluator, "accuracy", mock_accuracy)
    meta = [
        ("env0_out", {"dataset": range(2), "accuracy": 0.75}, None),
        ("env1_in", {"dataset": range(8), "accuracy": 0.5}, None),
        ("env1_out", {"dataset": range(2), "accuracy": 1.0}, None),
    ]
    evaluator_obj = evaluator.Evaluator([1], meta, 2, None, debug=debug)
    _, metrics = evaluator_obj.evaluate(None)
    assert metrics["train_out"] == pytest.approx(0.75)
    assert metrics["test_in"] == pytest.approx(0.5)
    assert metrics["test_out"] == pytest.approx(1.0)
    if debug:
        assert "test_target_all" not in metrics
    else:
        assert metrics["test_target_all"] == pytest.approx(0.6)


def test_bounded_scales_preserve_mean_and_limits(monkeypatch):
    # One strongly conflicting stage and four perfectly aligned stages.
    historical = make_model(monkeypatch, "completion")
    bounded = make_model(monkeypatch, "completion", gga_layer_scale_policy="bounded")
    names = list(historical._layer_param_groups)
    a = torch.tensor([1.0, 0.0])
    layer_grads = [
        dict.fromkeys(names, a),
        {name: -a if name == names[0] else a for name in names},
    ]
    old, _ = historical.calculate_layerwise_scales(layer_grads)
    new, _ = bounded.calculate_layerwise_scales(layer_grads)
    assert max(old.values()) > 2.0
    assert min(new.values()) >= 0.5 - 1e-6
    assert max(new.values()) <= 2.0 + 1e-6
    assert sum(new.values()) / len(new) == pytest.approx(1.0)
    assert new[names[0]] > new[names[1]]


def test_adaptive_budget_decreases_without_gain(monkeypatch):
    torch.manual_seed(21)
    model = make_model(monkeypatch, "v4")
    # A constant objective makes all candidates rejected deterministically.
    monkeypatch.setattr(
        model,
        "calculate_similarity_summary",
        lambda gradients: (torch.tensor(0.0), torch.tensor(0.0)),
    )
    x = [torch.randn(3, 4), torch.randn(3, 4)]
    y = [torch.tensor([0, 1, 0]), torch.tensor([1, 0, 1])]
    first = model.update_simulated_annealing(x, y)
    assert first["gga_candidate_count"] == 3
    assert first["gga_accepted_count"] == 0
    assert first["gga_ema_gain"] == 0.0
    assert first["gga_ema_accept_rate"] == 0.0
    assert first["gga_next_budget"] == 1
    second = model.update_simulated_annealing(x, y)
    assert second["gga_candidate_count"] == 1
    assert second["gga_next_budget"] == 1
