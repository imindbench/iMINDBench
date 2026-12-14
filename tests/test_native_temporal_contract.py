import pytest
from omegaconf import OmegaConf

from imindbench.utils import pipeline_contracts


def native_config():
    return OmegaConf.create(
        dict(
            root="/data",
            dirname="neuroprobe_2025",
            provider="neuroprobev2",
            subset_tier="lite",
            test_subject=1,
            test_session=1,
            label_mode="binary",
            task="speech",
            regime="within-session",
            uniquify_channel_ids_with_subject=True,
            uniquify_channel_ids_with_session=True,
        )
    )


def test_native_provider_keeps_existing_constructor(monkeypatch):
    class Provider:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def describe_selection(self):
            return {"derived_version": "1.3.0"}

    monkeypatch.setattr(pipeline_contracts, "get_dataset_class", lambda _: Provider)
    result = pipeline_contracts.build_processed_split_provider(
        dataset_provider="neuroprobev2",
        dataset_cfg=native_config(),
        split="train",
        fold_idx=0,
        regime="within-session",
    )
    assert "temporal_split_manifest_dir" not in result.kwargs


@pytest.mark.parametrize(
    "key,value",
    [
        ("regime", "hold-in-session"),
        ("train_sources", [{"provider": "kelesbyd2024"}]),
        ("merge_val_into_test", True),
        ("window_slicing_policy", "legacy_floor"),
        ("provider", "neuroprobe2025"),
        ("label_mode", "multiclass"),
    ],
)
def test_native_rejects_incompatible_protocols(key, value):
    cfg = native_config()
    cfg[key] = value
    with pytest.raises(ValueError, match="Native temporal evaluation requires"):
        pipeline_contracts.validate_native_temporal_config(cfg)


@pytest.mark.parametrize("version", [None, "1.1.2", "1.2.0", "legacy", 1.3])
def test_missing_or_incompatible_data_version_is_rejected(monkeypatch, version):
    class Provider:
        def __init__(self, **kwargs):
            pass

        def describe_selection(self):
            return {"derived_version": version}

    monkeypatch.setattr(pipeline_contracts, "get_dataset_class", lambda _: Provider)
    with pytest.raises(ValueError, match="processed 1.3.0"):
        pipeline_contracts.build_processed_split_provider(
            dataset_provider="neuroprobev2",
            dataset_cfg=native_config(),
            split="train",
            fold_idx=0,
            regime="within-session",
        )
