"""Packaged presets select the validation-defined Main folds."""

import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from imindbench import launch
from imindbench.utils.data_adapter import resolve_decodable_fold_indices
from imindbench.utils.pipeline_contracts import load_decodable_manifest


@pytest.mark.parametrize(
    "identity",
    [
        {},
        {"temporal_protocol": "shared-temporal-v2"},
        {"derived_version": "1.2.0"},
        {"derived_version": 1.3},
    ],
)
def test_cohort_requires_current_data_version(tmp_path, identity):
    (tmp_path / "neuroprobev2.json").write_text(
        json.dumps(
            {
                **identity,
                "tasks": {},
            }
        )
    )
    with pytest.raises(ValueError, match="derived_version='1.3.0'"):
        load_decodable_manifest(
            manifest_dir=str(tmp_path), dataset_provider="neuroprobev2"
        )


@pytest.mark.parametrize("preset,filtered", [("decodable", True), ("default", False)])
def test_temporal_presets_have_no_runtime_threshold(preset, filtered):
    with initialize_config_dir(config_dir=str(launch.CONF_DIR), version_base="1.1"):
        cfg = compose(
            config_name="config",
            overrides=[
                "paths=example",
                "dataset=kelesbyd2024",
                "model=logistic",
                "preprocessor=temporal_block_multi_stft_1000Hz",
                f"experiment={preset}",
            ],
        )
    assert "min_samples_per_class" not in cfg.dataset
    assert cfg.dataset.max_train_samples_per_subject is None
    assert cfg.dataset.decodable_subject_sessions_only is filtered
    assert cfg.dataset.regime == "within-session"
    assert cfg.dataset.window_slicing_policy == "ceil"
    assert cfg.dataset.merge_val_into_test is False
    assert cfg.runtime.preprocessed_split_cache_enabled is True


def test_packaged_main_membership_and_fold_masks():
    folder = Path(launch.POPULATION_DIR) / "processed_1.3.0"
    units = folds = 0
    for path in folder.glob("*.json"):
        manifest = json.loads(path.read_text())
        assert manifest["complete"] is True
        assert manifest["derived_version"] == "1.3.0"
        assert "temporal_protocol" not in manifest
        for task, selection in manifest["tasks"].items():
            expected = {
                row["subject_session"]: row
                for row in selection["subject_session_details"]
                if row["is_main"]
            }
            assert set(selection["subject_sessions"]) == set(expected)
            for name, row in expected.items():
                assert max(row["validation_auc"].values()) > 0.60
                subject, session = name.removeprefix("sub").split("_sess")
                actual = resolve_decodable_fold_indices(
                    dataset_cfg=OmegaConf.create(
                        dict(
                            provider=manifest["provider"],
                            regime="within-session",
                            task=task,
                            test_subject=int(subject),
                            test_session=int(session),
                            decodable_subject_sessions_only=True,
                        )
                    ),
                    paths_cfg=OmegaConf.create(
                        dict(decodable_subject_sessions_dir=str(folder))
                    ),
                    n_folds=2,
                )
                assert actual == row["supported_folds"]
                units += 1
                folds += len(actual)
    assert (units, folds) == (315, 620)


@pytest.mark.parametrize("custom_path", [False, True])
def test_original_cohort_overrides_are_rejected(tmp_path, custom_path):
    original = Path(launch.POPULATION_DIR) / "processed_1.1.2"
    option = ["--decodable-rule", original.name]
    if custom_path:
        (tmp_path / "neuroprobev2.json").write_bytes(
            (original / "neuroprobev2.json").read_bytes()
        )
        option = ["--decodable-dir", str(tmp_path)]
    args = launch.parser().parse_args(
        [
            "--dataset",
            "neuroprobev2",
            "--model",
            "logistic",
            "--preprocessor",
            "temporal_block_multi_stft_2048Hz",
            "--experiment",
            "decodable",
            "--task",
            "speech",
            "--target",
            "sub3_sess0",
            "--paths",
            "example",
            "--output-root",
            str(tmp_path / "runs"),
            *option,
        ]
    )
    with pytest.raises(ValueError, match="derived_version"):
        launch.build_commands(args)
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    "regime", ["hold-in-session", "hold-out-session", "hold-out-subject"]
)
def test_launcher_rejects_original_transfer_regimes(tmp_path, regime):
    args = launch.parser().parse_args(
        [
            "--dataset",
            "neuroprobev2",
            "--model",
            "popt",
            "--preprocessor",
            "temporal_block_multi_stft_2048Hz",
            "--experiment",
            "decodable",
            "--regime",
            regime,
            "--task",
            "speech",
            "--target",
            "sub3_sess0",
            "--output-root",
            str(tmp_path / "runs"),
        ]
    )
    with pytest.raises(ValueError, match="Native temporal evaluation requires"):
        launch.build_commands(args)
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("option", ["--decodable-rule", "--decodable-dir"])
def test_custom_cohort_requires_decodable_preset(tmp_path, option):
    args = launch.parser().parse_args(
        [
            "--dataset",
            "neuroprobev2",
            "--model",
            "logistic",
            "--preprocessor",
            "temporal_block_multi_stft_2048Hz",
            "--task",
            "speech",
            "--target",
            "sub3_sess0",
            "--output-root",
            str(tmp_path / "runs"),
            option,
            "processed_1.3.0",
        ]
    )
    with pytest.raises(ValueError, match="require experiment=decodable"):
        launch.build_commands(args)
    assert not (tmp_path / "runs").exists()
