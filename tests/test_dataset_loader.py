import importlib


def test_dataset_module_import():
    module = importlib.import_module("domainbed.datasets.datasets")
    assert module is not None


def test_transforms_module_import():
    module = importlib.import_module("domainbed.datasets.transforms")
    assert module is not None
