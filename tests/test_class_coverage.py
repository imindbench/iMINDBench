"""Raw coverage and manifest fold selection precede preprocessing."""

import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch_brain.data import ArrayDict, Data, Interval, RegularTimeSeries

from imindbench import launch
from imindbench.pipeline.temporal_split import generate_temporal_folds
from imindbench.preprocessors import build_preprocessor
from imindbench.preprocessors.base_preprocessor import BasePreprocessor
from imindbench.preprocessors.standardization_preprocessor import (
    StandardizationPreprocessor,
)
from imindbench.sklearn_runner import SKLearnRunner
from imindbench.utils import data_adapter, fold_helpers
from imindbench.utils.data_adapter import (
    build_neuroprobe_torch_fold,
    resolve_decodable_fold_indices,
)
from imindbench.utils.fold_helpers import (
    evaluate_variable_fold,
    iter_variable_channel_folds,
    run_processed_fold_loop,
)
from imindbench.utils.pipeline_contracts import (
    resolve_class_coverage_skip_result,
    validate_eval_config,
)

from . import test_temporal_block_cache

recording = test_temporal_block_cache.recording


@pytest.fixture
def historical_recording(tmp_path):
    """Real provider/loading path with ordinary H5 splits and no temporal metadata."""
    rid = "sub-CS41_ses-P41CSR1"
    path = tmp_path / "keles_byd_2024" / f"{rid}.h5"
    path.parent.mkdir()
    domain = Interval(start=[0.0], end=[100.0])
    starts = np.arange(0.1, 99, 0.5)
    splits, masks = Data(domain=domain), Data()
    for mode, task, n_classes in (
        ("binary", "speech", 2),
        ("multiclass", "face_num", 3),
    ):
        folds = generate_temporal_folds(
            starts, starts + 1, np.arange(len(starts)) % n_classes, domain=[0, 100]
        )
        for fold, parts in folds.items():
            for split, interval in parts.items():
                key = f"full${mode}$within_session${task}$fold{fold}${split}"
                setattr(splits, key, interval)
                setattr(masks, key, np.ones(2, dtype=bool))
    channels = ArrayDict(id=np.array(["a", "b"]), name=np.array(["a", "b"]))
    for axis in ("r", "a", "s"):
        setattr(channels, f"coord_byd_mni152_{axis}", np.array([1.0, 2.0]))
    data = Data(
        brainset=Data(derived_version="1.1.2"),
        domain=domain,
        session=Data(id=rid),
        subject=Data(id="41"),
        seeg_data=RegularTimeSeries(
            sampling_rate=10, data=np.arange(2000, dtype=np.float32).reshape(1000, 2)
        ),
        channels=channels,
        splits=splits,
        channel_splits=masks,
    )
    with h5py.File(path, "w") as handle:
        data.to_hdf5(handle)
        handle["seeg_data"].attrs.update(unit="uV", scale_to_uV=1.0)
    cfg = OmegaConf.create(
        dict(
            root=str(tmp_path),
            dirname=path.parent.name,
            provider="kelesbyd2024",
            subset_tier="full",
            label_mode="binary",
            task="speech",
            test_subject=41,
            test_session=1,
            regime="within-session",
            uniquify_channel_ids_with_subject=True,
            uniquify_channel_ids_with_session=True,
        )
    )
    return cfg, path


def limit_split(
    path, *, n_per_class, classes=(0, 1), mode="binary", task="speech", split="val"
):
    with h5py.File(path, "r+") as handle:
        group = handle["splits"][f"full${mode}$within_session${task}$fold0${split}"]
        labels = group["label"][:]
        selected = np.sort(
            np.concatenate(
                [np.flatnonzero(labels == label)[:n_per_class] for label in classes]
            )
        )
        for field in ("start", "end", "label"):
            values = group[field][:][selected]
            del group[field]
            group.create_dataset(field, data=values)


def evaluation_config(dataset_cfg, pre_cfg):
    with initialize_config_dir(config_dir=str(launch.CONF_DIR), version_base="1.1"):
        cfg = compose(
            config_name="config",
            overrides=[
                "paths=example",
                "dataset=kelesbyd2024",
                "model=logistic",
                "preprocessor=stft_1000Hz",
            ],
        )
    cfg.dataset = OmegaConf.merge(dataset_cfg, {"merge_val_into_test": False})
    cfg.preprocessor = pre_cfg
    cfg.runner.num_workers = 0
    cfg.runner.persistent_workers = False
    return cfg


def run(dataset_cfg, pre_cfg, *, paths_cfg=None):
    from functools import partial

    cfg = evaluation_config(dataset_cfg, pre_cfg)
    folds = iter_variable_channel_folds(
        n_folds=2,
        dataset_cfg=dataset_cfg,
        preprocessor=build_preprocessor(pre_cfg),
        preprocessor_cfg=pre_cfg,
        paths_cfg=paths_cfg,
        seed=42,
        require_coords=False,
        needs_pool=False,
    )
    population, _, _ = run_processed_fold_loop(
        fold_iter=folds,
        evaluate_fold=partial(
            evaluate_variable_fold, cfg=cfg, runner=SKLearnRunner(cfg), seed=42
        ),
        data_load_time=0,
    )
    return population["one_second_after_onset"]


@pytest.mark.parametrize("n_val", [0, 1, 9])
def test_all_keeps_small_valid_native_folds_and_skips_empty_before_filtering(
    recording, n_val
):
    cfg, filt, _, path, _ = recording
    limit_split(path, n_per_class=n_val)
    rows = run(cfg, OmegaConf.create(dict(chain=[filt])))["folds"]
    assert [row["fold_idx"] for row in rows] == [0, 1]
    assert rows[0]["val_class_counts"] == ({0: n_val, 1: n_val} if n_val else {})
    assert (rows[0].get("status") == "skipped") == (n_val == 0)
    assert "class_support" not in rows[0]
    assert len(list(Path(filt["cache_dir"]).rglob("*.npy"))) == (3 if n_val == 0 else 6)
    if not n_val:
        assert rows[0]["insufficient_splits"] == ["val"]
        assert rows[0]["temporal_selection"]["derived_version"] == "1.3.0"


def test_original_recordings_require_original_release(historical_recording):
    cfg, _ = historical_recording
    with pytest.raises(
        ValueError,
        match=r"expected brainset\.derived_version='1\.3\.0', found '1\.1\.2'",
    ):
        run(cfg, OmegaConf.create(dict(name="raw")))


def write_manifest(cfg, tmp_path, *, members=None, details=None):
    folder = tmp_path / "manifests"
    folder.mkdir(exist_ok=True)
    payload = {
        "subject_sessions": members
        if members is not None
        else [f"sub{cfg.test_subject}_sess{cfg.test_session}"]
    }
    if details is not None:
        payload["subject_session_details"] = details
    (folder / f"{cfg.provider}.json").write_text(
        json.dumps({"derived_version": "1.3.0", "tasks": {cfg.task: payload}})
    )
    return OmegaConf.create(dict(decodable_subject_sessions_dir=str(folder)))


def test_main_selects_manifest_folds_before_native_filtering(
    recording, tmp_path, monkeypatch
):
    cfg, filt, _, _, _ = recording
    cfg.decodable_subject_sessions_only = True
    paths = write_manifest(
        cfg,
        tmp_path,
        details=[dict(subject_session="sub41_sess1", supported_folds=[1])],
    )
    seeds = []
    original = fold_helpers.build_neuroprobe_torch_fold

    def build(*args, **kwargs):
        seeds.append((kwargs["fold_idx"], kwargs["seed"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(fold_helpers, "build_neuroprobe_torch_fold", build)
    rows = run(cfg, OmegaConf.create(dict(chain=[filt])), paths_cfg=paths)["folds"]
    assert seeds == [(1, 43)]
    assert [row["fold_idx"] for row in rows] == [1]
    assert len(list(Path(filt["cache_dir"]).rglob("*.npy"))) == 3
    with pytest.raises(ValueError, match="excluded.*supported_folds"):
        build_neuroprobe_torch_fold(
            cfg,
            build_preprocessor(OmegaConf.create(dict(chain=[filt]))),
            paths_cfg=paths,
            fold_idx=0,
            seed=42,
        )


@pytest.mark.parametrize("details", [None, [dict(subject_session="sub41_sess1")]])
def test_manifest_requires_explicit_supported_folds(recording, tmp_path, details):
    cfg, *_ = recording
    cfg.decodable_subject_sessions_only = True
    paths = write_manifest(cfg, tmp_path, details=details)
    with pytest.raises(ValueError, match="requires supported_folds"):
        resolve_decodable_fold_indices(dataset_cfg=cfg, paths_cfg=paths, n_folds=2)


def test_details_cannot_admit_nonmember(recording, tmp_path):
    cfg, *_ = recording
    cfg.decodable_subject_sessions_only = True
    paths = write_manifest(
        cfg,
        tmp_path,
        members=[],
        details=[dict(subject_session="sub41_sess1", supported_folds=[0, 1])],
    )
    with pytest.raises(ValueError, match="filtered out all training recordings"):
        resolve_decodable_fold_indices(dataset_cfg=cfg, paths_cfg=paths, n_folds=2)


@pytest.mark.parametrize(
    "folds,error",
    [
        ([], ValueError),
        ([2], ValueError),
        ([0, 0], ValueError),
        ([True], TypeError),
        (["1"], TypeError),
        ([-1], TypeError),
        (None, TypeError),
    ],
)
def test_invalid_manifest_folds_fail(recording, tmp_path, folds, error):
    cfg, *_ = recording
    cfg.decodable_subject_sessions_only = True
    paths = write_manifest(
        cfg,
        tmp_path,
        details=[dict(subject_session="sub41_sess1", supported_folds=folds)],
    )
    with pytest.raises(error, match="supported_folds"):
        resolve_decodable_fold_indices(dataset_cfg=cfg, paths_cfg=paths, n_folds=2)


@pytest.mark.parametrize(
    "counts,merge,insufficient",
    [
        (({}, {0: 1, 1: 1}, {0: 1, 1: 1}), False, ["train"]),
        (({0: 1}, {0: 1, 1: 1}, {0: 1, 1: 1}), False, ["train"]),
        (({0: 1, 1: 1}, {}, {0: 1, 1: 1}), False, ["val"]),
        (({0: 1, 1: 1}, {0: 1, 1: 1}, {}), False, ["test"]),
        (({0: 1, 1: 1, 2: 1}, {0: 1, 1: 1}, {1: 1, 2: 1}), False, None),
        (({0: 1, 1: 1}, {0: 1, 2: 1}, {0: 1, 1: 1}), False, ["val"]),
        (({0: 1, 1: 1}, {0: 1}, {1: 1}), True, None),
        (({0: 1, 1: 1}, {}, {0: 1, 1: 1}), True, None),
        (({0: 1, 1: 1}, {}, {0: 1}), True, ["eval"]),
        (({0: 1, 1: 1}, {0: 1}, {2: 1}), True, None),
    ],
)
def test_basic_coverage_preserves_multiclass_and_merge_semantics(
    counts, merge, insufficient
):
    result = resolve_class_coverage_skip_result(*counts, merge_val_into_test=merge)
    assert (result is None) == (insufficient is None)
    if result:
        assert result["insufficient_splits"] == insufficient
        assert all(
            f"{split}_class_counts" in result for split in ("train", "val", "test")
        )


@pytest.mark.parametrize(
    "key",
    ["min_samples_per_class", "main_min_samples_per_class", "main_membership_required"],
)
@pytest.mark.parametrize("value", [None, 10])
def test_removed_runtime_threshold_fields_fail_with_manifest_guidance(key, value):
    with pytest.raises(ValueError, match=key) as exc:
        validate_eval_config(OmegaConf.create(dict(dataset={key: value})))
    assert "manifest" in str(exc.value)


@pytest.mark.parametrize(
    "details",
    [
        [dict(subject_session="sub42_sess1", supported_folds=[1])],
        [
            dict(subject_session="sub41_sess1"),
            dict(subject_session="sub42_sess1", supported_folds=[1]),
        ],
    ],
)
def test_masked_manifest_cannot_fall_back_to_all_folds(recording, tmp_path, details):
    cfg, *_ = recording
    cfg.decodable_subject_sessions_only = True
    paths = write_manifest(cfg, tmp_path, details=details)
    with pytest.raises(ValueError, match="requires supported_folds"):
        resolve_decodable_fold_indices(dataset_cfg=cfg, paths_cfg=paths, n_folds=2)


def test_empty_raw_train_skips_before_standardization(recording, monkeypatch):
    cfg, _, _, path, _ = recording
    limit_split(path, n_per_class=0, split="train")

    def forbidden(*args, **kwargs):
        raise AssertionError("Empty raw train reached preprocessing")

    monkeypatch.setattr(StandardizationPreprocessor, "fit_split", forbidden)
    pre_cfg = OmegaConf.create(
        dict(name="standardize", mode="per_channel_samples_time_pooled")
    )
    fold = build_neuroprobe_torch_fold(
        cfg,
        build_preprocessor(pre_cfg),
        preprocessor_cfg=pre_cfg,
        fold_idx=0,
        seed=42,
        require_coords=False,
        needs_pool=False,
    )
    result = evaluate_variable_fold(
        0, {"fold": fold}, cfg=evaluation_config(cfg, pre_cfg), runner=None, seed=42
    )
    assert result["status"] == "skipped"
    assert result["insufficient_splits"] == ["train"]
    assert result["train_class_counts"] == {}
    assert result["val_class_counts"]


@pytest.mark.parametrize("change", ["empty_train", "unseen_val", "duplicate_train"])
def test_transformed_coverage_preserves_raw_diagnostics(recording, monkeypatch, change):
    cfg, *_ = recording
    pre_cfg = OmegaConf.create(dict(name="raw"))

    class Transform(BasePreprocessor):
        def transform_samples(self, samples):
            rows = list(samples)
            if rows[0]["split"] == "train":
                if change == "empty_train":
                    return []
                if change == "duplicate_train":
                    return rows + rows
            if rows[0]["split"] == "val" and change == "unseen_val":
                return [{**row, "y": row["y"] + 1} for row in rows]
            return rows

    fold = build_neuroprobe_torch_fold(
        cfg,
        Transform(pre_cfg),
        preprocessor_cfg=pre_cfg,
        fold_idx=0,
        seed=42,
        require_coords=False,
        needs_pool=False,
    )
    eval_cfg = evaluation_config(cfg, pre_cfg)
    if change != "duplicate_train":

        def forbidden(*args, **kwargs):
            raise AssertionError(
                "Invalid transformed samples reached shuffled DataLoader"
            )

        monkeypatch.setattr(fold_helpers, "build_torch_split_loaders", forbidden)
    result = evaluate_variable_fold(
        0, {"fold": fold}, cfg=eval_cfg, runner=SKLearnRunner(eval_cfg), seed=42
    )
    for split in ("train", "val", "test"):
        key = f"{split}_class_counts"
        assert result[key] == fold["metadata"][key]
    if change == "duplicate_train":
        assert "test_roc_auc" in result
        assert len(fold["train_split"]) == 2 * sum(
            result["train_class_counts"].values()
        )
    else:
        assert result["status"] == "skipped"
        assert result["insufficient_splits"] == (
            ["train"] if change == "empty_train" else ["val"]
        )


def test_empty_target_normalization_anchor_fails_before_source_fit(
    tmp_path, monkeypatch
):
    def provider(*, dataset_provider, split, regime, **kwargs):
        rid = (
            "sub_1_trial1"
            if dataset_provider == "neuroprobev2"
            else "sub-CS41_ses-P41CSR1"
        )
        starts = np.arange(4, dtype=float)
        recording = Data(
            domain=Interval(start=[0.0], end=[30.0]),
            seeg_data=RegularTimeSeries(
                sampling_rate=10.0, data=np.arange(300, dtype=np.float32).reshape(-1, 1)
            ),
        )
        instance = SimpleNamespace(
            recording_ids=[rid],
            get_sampling_intervals=lambda: {
                rid: Interval(start=starts, end=starts + 1, label=np.arange(4) % 2)
            },
            get_recording=lambda recording_id: recording,
            get_channel_metadata=lambda recording_id: dict(
                indices=np.array([0]),
                ids=np.array([rid + "_ch0"]),
                names=np.array(["ch0"]),
                included_mask=np.array([True]),
            ),
            describe_selection=lambda: dict(
                provider=dataset_provider, recording_ids=[rid]
            ),
        )
        if dataset_provider == "neuroprobev2" and split == "train":
            instance.get_sampling_intervals = lambda: {
                "sub_1_trial1": Interval(
                    start=[], end=[], label=np.array([], dtype=int)
                )
            }
        return instance

    monkeypatch.setattr(data_adapter, "build_processed_split_provider", provider)
    cfg = OmegaConf.create(
        dict(
            provider="neuroprobev2",
            root=str(tmp_path),
            dirname="recordings",
            subset_tier="full",
            label_mode="binary",
            task="onset",
            regime="within-session",
            test_subject=1,
            test_session=1,
            train_sources=[dict(provider="kelesbyd2024", regime="hold-in-session")],
            uniquify_channel_ids_with_subject=True,
            uniquify_channel_ids_with_session=True,
        )
    )

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Empty normalization anchor was checked after source fitting"
        )

    monkeypatch.setattr(StandardizationPreprocessor, "fit_split", forbidden)
    pre_cfg = OmegaConf.create(
        dict(name="standardize", mode="per_channel_samples_time_pooled")
    )
    with pytest.raises(ValueError, match="normalization train split is empty"):
        build_neuroprobe_torch_fold(
            cfg,
            build_preprocessor(pre_cfg),
            preprocessor_cfg=pre_cfg,
            fold_idx=0,
            seed=42,
            require_coords=False,
            needs_pool=False,
        )


def test_removed_threshold_field_preserves_prepared_cache_and_feature_state(
    recording, monkeypatch
):
    cfg, filt, _, _, _ = recording
    cfg.min_samples_per_class = None
    first = test_temporal_block_cache.build(
        cfg, filt, final_cache=True, standardize=True
    )
    prepared = list((Path(cfg.root) / "prepared").rglob("manifest.json"))
    assert len(prepared) == 1
    identity = json.loads(prepared[0].read_text())["identity"]
    assert "min_samples_per_class" not in identity
    assert not any(key.endswith("_class_counts") for key in identity)
    del cfg.min_samples_per_class

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Removing the threshold field changed prepared-cache identity"
        )

    monkeypatch.setattr(StandardizationPreprocessor, "fit_split", forbidden)
    second = test_temporal_block_cache.build(
        cfg, filt, final_cache=True, standardize=True
    )
    assert list((Path(cfg.root) / "prepared").rglob("manifest.json")) == prepared
    for split in ("train", "val", "test"):
        left, right = first[f"{split}_split"], second[f"{split}_split"]
        assert left.training_window_records() == right.training_window_records()
        for a, b in zip(left, right, strict=True):
            np.testing.assert_array_equal(a["x"], b["x"])
    np.testing.assert_equal(first["preprocess_state"], second["preprocess_state"])
