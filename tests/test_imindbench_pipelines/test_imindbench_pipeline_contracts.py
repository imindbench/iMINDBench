import os

import pytest
from omegaconf import OmegaConf

os.environ.setdefault("ROOT_DIR_BRAINTREEBANK", "/tmp")

from imindbench.preprocessors import PREPROCESSOR_REGISTRY
from imindbench.utils.pipeline_contracts import (
    resolve_train_source_configs,
    validate_eval_config,
)


def _cfg(preprocessor):
    return OmegaConf.create(
        {
            "dataset": {
                "root": "/tmp",
                "dirname": "neuroprobe_2025",
                "provider": "neuroprobev2",
                "subset_tier": "lite",
                "label_mode": "binary",
                "task": "onset",
                "test_subject": 1,
                "test_session": 1,
                "regime": "within-session",
                "brain_area_key": "localization_DesikanKilliany",
                "coordinate_profile": "popt_lip",
                "uniquify_channel_ids_with_subject": True,
                "uniquify_channel_ids_with_session": False,
                "merge_val_into_test": False,
            },
            "model": {
                "name": "cnn",
                "backend": "torch",
                "requires_aligned_channels": True,
                "requires_coords": False,
            },
            "preprocessor": preprocessor,
            "runtime": {"seed": 0, "overwrite": True},
            "submitter": {
                "author": "tester",
                "organization": "org",
                "organization_url": "https://example.com",
            },
        }
    )


def test_validate_eval_config_accepts_top_level_region_intersection_pool():
    cfg = _cfg({"name": "region_intersection_pool"})
    validate_eval_config(cfg)


def test_validate_eval_config_accepts_unnamed_chain_with_region_pool():
    cfg = _cfg({"chain": [{"name": "raw"}, {"name": "region_intersection_pool"}]})
    validate_eval_config(cfg)


@pytest.mark.parametrize(
    "preprocessor, error, message",
    [
        ({"chain": []}, ValueError, "non-empty list"),
        ({"chain": None}, ValueError, "non-empty list"),
        ({"chain": {"name": "raw"}}, ValueError, "non-empty list"),
        ({"chain": [None]}, TypeError, "must be a mapping"),
        ({"chain": [{}]}, TypeError, "name must be a str"),
        ({"chain": [{"name": "typo"}]}, ValueError, "unknown preprocessor"),
        ({"name": "old_label", "chain": [{"name": "raw"}]}, ValueError, "chain-level"),
    ],
)
def test_validate_eval_config_rejects_invalid_chains(preprocessor, error, message):
    with pytest.raises(error, match=message):
        validate_eval_config(_cfg(preprocessor))


@pytest.mark.parametrize(
    "key,value,error",
    [
        ("optimizer", "TypoAdamW", ValueError),
        ("optimizer", "adam", ValueError),
        ("optimizer", "Optimizer", ValueError),
        ("optimizer", "lr_scheduler", ValueError),
        ("optimizer", None, TypeError),
        ("optimizer", 1, TypeError),
        ("training_mode", "step_based", ValueError),
        ("training_mode", "", ValueError),
        ("training_mode", None, TypeError),
        ("training_mode", True, TypeError),
    ],
)
def test_validate_eval_config_rejects_invalid_torch_training_settings(
    key, value, error
):
    cfg = _cfg({"name": "region_intersection_pool"})
    cfg.model[key] = value
    with pytest.raises(error, match=f"model.{key}"):
        validate_eval_config(cfg)


@pytest.mark.parametrize("optimizer", ["Adam", "AdamW", "SGD"])
@pytest.mark.parametrize("training_mode", ["epoch_based", "steps_based"])
def test_validate_eval_config_accepts_torch_training_settings(optimizer, training_mode):
    cfg = _cfg({"name": "region_intersection_pool"})
    cfg.model.optimizer = optimizer
    cfg.model.training_mode = training_mode
    validate_eval_config(cfg)


def test_within_session_aligned_model_does_not_require_region_pool():
    cfg = _cfg({"name": "raw"})
    validate_eval_config(cfg)


def test_validate_eval_config_accepts_default_coordinate_profile_when_missing():
    cfg = _cfg({"name": "region_intersection_pool"})
    del cfg.dataset["coordinate_profile"]

    validate_eval_config(cfg)


def test_validate_eval_config_rejects_unknown_coordinate_profile():
    cfg = _cfg({"name": "region_intersection_pool"})
    cfg.dataset.coordinate_profile = "unknown_profile"

    with pytest.raises(ValueError, match="dataset.coordinate_profile"):
        validate_eval_config(cfg)


def test_validate_eval_config_rejects_removed_seegnificant_profile():
    cfg = _cfg({"name": "region_intersection_pool"})
    cfg.dataset.coordinate_profile = "seegnificant_mni"

    with pytest.raises(ValueError, match="dataset.coordinate_profile"):
        validate_eval_config(cfg)


@pytest.mark.parametrize(
    "name",
    ["context_window", "crop_to_target_window", "time_domain_filter_diver_style"],
)
def test_removed_context_stages_cannot_read_across_splits(name):
    assert name not in PREPROCESSOR_REGISTRY
    with pytest.raises(ValueError, match="temporal_block_filter"):
        validate_eval_config(_cfg({"chain": [{"name": name}]}))


def test_removed_preprocessors_are_not_registered():
    assert "channel_subselect" not in PREPROCESSOR_REGISTRY
    assert "downsample_pad" not in PREPROCESSOR_REGISTRY
    assert "laplacian_stft" not in PREPROCESSOR_REGISTRY
    assert "laplacian_rereference" in PREPROCESSOR_REGISTRY
    assert "raw" in PREPROCESSOR_REGISTRY


@pytest.mark.parametrize(
    "preprocessors",
    [(None, None), ("multi_stft_2048Hz", "multi_stft_1000Hz")],
)
def test_resolve_train_source_configs_inherit_profile_and_resolve_presets(
    preprocessors,
):
    cfg = _cfg({"name": "region_intersection_pool"})
    cfg.dataset.regime = "within-session"
    cfg.dataset.provider = "neuroprobev2"
    cfg.dataset.coordinate_profile = "diver_mni"
    cfg.dataset.train_sources = [
        {
            "provider": "neuroprobev2",
            "root": "/tmp",
            "dirname": "neuroprobe_2025",
            "subset_tier": "lite",
            "test_subject": 1,
            "test_session": 1,
            "regime": "hold-in-session",
            "train_sample_fraction": 1.0,
        },
        {
            "provider": "kelesbyd2024",
            "root": "/tmp",
            "dirname": "keles_byd_2024",
            "subset_tier": "full",
            "test_subject": 41,
            "test_session": 1,
            "regime": "hold-in-session",
            "train_sample_fraction": 1.0,
        },
    ]

    for source, preprocessor in zip(
        cfg.dataset.train_sources, preprocessors, strict=True
    ):
        if preprocessor is not None:
            source.preprocessor = preprocessor

    sources = resolve_train_source_configs(cfg.dataset)

    assert [source["coordinate_profile"] for source in sources] == [
        "diver_mni",
        "diver_mni",
    ]
    assert [source["preprocessor"] for source in sources] == list(preprocessors)


@pytest.mark.parametrize("submitter", [None, {}, {"author": None}, {"author": "A"}])
def test_validate_eval_config_accepts_optional_attribution(submitter):
    cfg = _cfg({"name": "region_intersection_pool"})
    cfg.submitter = submitter
    validate_eval_config(cfg)
    del cfg["submitter"]
    validate_eval_config(cfg)


@pytest.mark.parametrize("submitter", [42, {"author": 42}, {"organization": []}])
def test_validate_eval_config_rejects_invalid_attribution(submitter):
    cfg = _cfg({"name": "region_intersection_pool"})
    cfg.submitter = submitter
    with pytest.raises((TypeError, ValueError), match="submitter"):
        validate_eval_config(cfg)
