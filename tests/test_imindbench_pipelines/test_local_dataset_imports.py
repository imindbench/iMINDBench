"""Dataset selection resolves benchmark-local views without eager data imports."""

import builtins
import importlib
import subprocess
import sys
import types

from imindbench.utils.pipeline_contracts import get_dataset_class


def test_pipeline_contract_module_import_is_lazy(monkeypatch):
    original_import = builtins.__import__

    def reject_eager_dataset_import(
        name, globals=None, locals=None, fromlist=(), level=0
    ):
        if name in {"imindbench.datasets", "torch_brain.datasets"} or (
            name == "imindbench" and "datasets" in fromlist
        ):
            raise AssertionError("Recording infrastructure imported eagerly")
        return original_import(name, globals, locals, fromlist, level)

    # Restore both the import cache and its parent-package attribute after reload.
    monkeypatch.delattr(sys.modules["imindbench.utils"], "pipeline_contracts")
    monkeypatch.delitem(sys.modules, "imindbench.utils.pipeline_contracts")
    monkeypatch.setattr(builtins, "__import__", reject_eager_dataset_import)
    module = importlib.import_module("imindbench.utils.pipeline_contracts")
    assert callable(module.get_dataset_class)


def test_processed_providers_resolve_from_local_datasets(monkeypatch):
    import imindbench

    classes = {
        "neuroprobev2": type("NeuroprobeV2", (), {}),
        "neuroprobe2025": type("Neuroprobe2025", (), {}),
        "kelesbyd2024": type("KelesBYD2024", (), {}),
        "berezutskayapippi2022": type("BerezutskayaPippi2022", (), {}),
    }
    module = types.ModuleType("imindbench.datasets")
    for cls in classes.values():
        setattr(module, cls.__name__, cls)
    monkeypatch.setattr(imindbench, "datasets", module, raising=False)
    monkeypatch.setitem(sys.modules, "imindbench.datasets", module)
    for provider, expected in classes.items():
        assert get_dataset_class(provider) is expected


def test_public_views_are_owned_by_imindbench():
    from imindbench import datasets

    for provider, name in [
        ("neuroprobev2", "NeuroprobeV2"),
        ("neuroprobe2025", "Neuroprobe2025"),
        ("kelesbyd2024", "KelesBYD2024"),
        ("berezutskayapippi2022", "BerezutskayaPippi2022"),
    ]:
        cls = get_dataset_class(provider)
        assert cls is getattr(datasets, name)
        assert cls.__module__.startswith("imindbench.datasets.")


def test_pippi_metadata_does_not_import_recording_or_preparation_dependencies(tmp_path):
    code = """
import importlib.abc
import sys

class NoHeavyDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch_brain', 'torch', 'boto3', 'dandi', 'neuroprobe'}:
            raise AssertionError('PIPPI metadata imported ' + fullname)

sys.meta_path.insert(0, NoHeavyDependencies())
from imindbench.pipeline.pippi_subset_tiers import (
    PIPPI_SUBSET_TIERS, pippi_subject_numbers_for_subset_tier, pippi_subset_tiers_for_subject,
)
assert PIPPI_SUBSET_TIERS == ('full', 'high-cov', 'low-cov')
assert pippi_subject_numbers_for_subset_tier('high-cov') == frozenset({1, 9, 21, 23, 42})
assert pippi_subset_tiers_for_subject(1) == ('full', 'high-cov')
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
