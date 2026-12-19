"""Native pooled folds retain donor train boundaries, masks and source identity."""

import gc
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch_brain.data import ArrayDict, Data, Interval, RegularTimeSeries

from imindbench import launch
from imindbench.pipeline.temporal_split import (
    MOVIE_DERIVED_VERSION,
    generate_temporal_folds,
    temporal_metadata,
)
from imindbench.preprocessors import build_preprocessor
from imindbench.utils.collate import variable_channel_collate
from imindbench.utils.data_adapter import build_neuroprobe_torch_fold
from imindbench.utils.pipeline_contracts import validate_eval_config


def write_recording(root, dirname, rid, subject, channels, step, tier="full"):
    domain = Interval(start=[0.0], end=[100.0])
    starts = np.arange(0.1, 99, step)
    folds = generate_temporal_folds(
        starts, starts + 1, np.arange(len(starts)) % 2, domain=[0, 100]
    )
    splits, masks = Data(domain=domain), Data()
    for fold, parts in folds.items():
        for split, interval in parts.items():
            key = f"{tier}$binary$within_session$speech$fold{fold}${split}"
            setattr(splits, key, interval)
            setattr(masks, key, np.ones(channels, dtype=bool))
    chan = ArrayDict(
        id=np.array([f"LOFC{i + 1}" for i in range(channels)]),
        name=np.array([f"LOFC{i + 1}" for i in range(channels)]),
    )
    chan.label_destrieux = np.repeat("ctx_lh_G_temp_sup-Lateral", channels)
    for field in (
        "coord_byd_mni152_r",
        "coord_byd_mni152_a",
        "coord_byd_mni152_s",
        "coord_acpc_x",
        "coord_acpc_y",
        "coord_acpc_z",
    ):
        setattr(chan, field, np.arange(channels, dtype=float) + 10)
    data = Data(
        domain=domain,
        brainset=Data(derived_version=MOVIE_DERIVED_VERSION),
        subject=Data(id=str(subject)),
        session=Data(id=rid),
        channels=chan,
        seeg_data=RegularTimeSeries(
            sampling_rate=100.0,
            data=np.random.default_rng(subject)
            .normal(size=(10000, channels))
            .astype(np.float32),
        ),
        splits=splits,
        channel_splits=masks,
    )
    path = root / dirname / f"{rid}.h5"
    path.parent.mkdir(exist_ok=True)
    with h5py.File(path, "w") as handle:
        data.to_hdf5(handle)
        handle.attrs["temporal_splits_json"] = json.dumps(temporal_metadata([0, 100]))
        handle["seeg_data"].attrs.update(unit="uV", scale_to_uV=1.0)
    return path


@pytest.fixture
def native_pool(tmp_path):
    target = write_recording(
        tmp_path, "keles_byd_2024", "sub-CS41_ses-P41CSR1", 41, 2, 0.5
    )
    write_recording(tmp_path, "keles_byd_2024", "sub-CS42_ses-P42CSR1", 42, 3, 0.25)
    write_recording(
        tmp_path,
        "berezutskaya_pippi_2022",
        "sub-1_ses-iemu_task-film_acq-1_run-1",
        1,
        4,
        0.25,
    )
    manifest = tmp_path / "cohort"
    manifest.mkdir()
    for provider, entries in {
        "kelesbyd2024": [("sub41_sess1", [0, 1]), ("sub42_sess1", [0])],
        "berezutskayapippi2022": [("sub1_sess1", [0, 1])],
    }.items():
        (manifest / f"{provider}.json").write_text(
            json.dumps(
                dict(
                    derived_version="1.3.0",
                    tasks={
                        "speech": dict(
                            subject_sessions=[e[0] for e in entries],
                            subject_session_details=[
                                dict(subject_session=k, supported_folds=v)
                                for k, v in entries
                            ],
                        )
                    },
                )
            )
        )
    with initialize_config_dir(config_dir=str(launch.CONF_DIR), version_base="1.1"):
        cfg = compose(
            config_name="config",
            overrides=[
                "paths=example",
                "dataset=kelesbyd2024",
                "model=popt",
                "preprocessor=temporal_block_multi_stft_1000Hz",
                "experiment=decodable",
            ],
        )
    OmegaConf.set_struct(cfg, False)
    cfg.dataset.root = str(tmp_path)
    cfg.dataset.task = "speech"
    cfg.dataset.test_subject = 41
    cfg.dataset.test_session = 1
    cfg.dataset.max_train_samples_per_subject = "auto"
    cfg.paths.decodable_subject_sessions_dir = str(manifest)
    cfg.preprocessor = OmegaConf.create(
        dict(
            chain=[
                dict(
                    name="temporal_block_filter",
                    sampling_rate=100,
                    cache_dir=str(tmp_path / "blocks"),
                    notch_freqs=[20],
                    high_pass_hz=0.5,
                ),
                dict(name="standardize", mode="global_robust_scalar"),
            ]
        )
    )
    return cfg, target


def prepare(cfg, fold=0, source_cache=None):
    return build_neuroprobe_torch_fold(
        cfg.dataset,
        build_preprocessor(cfg.preprocessor),
        preprocessor_cfg=cfg.preprocessor,
        paths_cfg=cfg.paths,
        fold_idx=fold,
        seed=42 + fold,
        require_coords=True,
        needs_pool=False,
        train_source_cache_enabled=source_cache is not None,
        train_source_cache_dir=source_cache,
    )


def add_sources(cfg):
    cfg.dataset.train_sources = [
        dict(
            provider=provider,
            dirname=dirname,
            root=cfg.dataset.root,
            subset_tier="full",
            test_subject=subject,
            test_session=1,
            regime="hold-in-session",
            brain_area_key="label_destrieux",
        )
        for provider, dirname, subject in [
            ("kelesbyd2024", "keles_byd_2024", 41),
            ("berezutskayapippi2022", "berezutskaya_pippi_2022", 1),
        ]
    ]


@pytest.mark.parametrize("multi_dataset", [False, True])
@pytest.mark.parametrize("fold_idx", [0, 1])
def test_native_pool_retains_target_splits_and_masks(
    native_pool, multi_dataset, fold_idx
):
    cfg, _ = native_pool
    reference = prepare(cfg, fold_idx)
    target_records = {
        split: reference[f"{split}_split"].training_window_records()
        for split in ("train", "val", "test")
    }
    target_selection = reference["train_split"].get_split_summary()["selection"]
    assert target_selection["recording_filter"] == {
        "name": "decodable_subject_sessions",
        "recording_ids": ["sub-CS41_ses-P41CSR1"],
    }
    n = len(target_records["train"])
    if multi_dataset:
        add_sources(cfg)
    else:
        cfg.dataset.regime = "hold-in-session"
    validate_eval_config(cfg)
    pooled = prepare(cfg, fold_idx)
    for split in ("val", "test"):
        assert (
            pooled[f"{split}_split"].training_window_records() == target_records[split]
        )
    records = pooled["train_split"].training_window_records()
    expected_digest = hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert pooled["metadata"]["train_selection"]["sha256"] == expected_digest
    from imindbench.utils.fold_helpers import run_processed_fold_loop

    result, _, _ = run_processed_fold_loop(
        fold_iter=[{"fold_idx": fold_idx, "fold": pooled}],
        evaluate_fold=lambda *_: {"test_accuracy": 0.5, "test_roc_auc": 0.5},
        data_load_time=0,
    )
    assert (
        next(iter(result.values()))["folds"][0]["train_selection"]["sha256"]
        == expected_digest
    )
    target_id = "sub-CS41_ses-P41CSR1"
    expected_recordings = {target_id}
    if fold_idx == 0:
        expected_recordings.add("sub-CS42_ses-P42CSR1")
    if multi_dataset:
        expected_recordings = {"kelesbyd2024/" + rid for rid in expected_recordings}
        expected_recordings.add(
            "berezutskayapippi2022/sub-1_ses-iemu_task-film_acq-1_run-1"
        )
        target_id = "kelesbyd2024/" + target_id
    assert {r["recording_id"] for r in records} == expected_recordings
    assert len(records) == n * len(expected_recordings)
    assert sum(r["recording_id"] == target_id for r in records) == n
    # Every contributing window is inside its own prepared training block.
    datasets = (
        pooled["train_split"]._datasets if multi_dataset else [pooled["train_split"]]
    )
    for dataset in datasets:
        for row in dataset.training_window_records():
            bounds = dataset.provider.get_temporal_block(row["recording_id"])["bounds"]
            assert bounds[0] <= row["start"] < row["end"] <= bounds[1]
    samples = [dataset[0] for dataset in datasets]
    batch = variable_channel_collate(samples)
    assert batch["dataset_providers"] == [
        sample["dataset_provider"] for sample in samples
    ]
    if multi_dataset:
        assert samples[0]["x"].shape[0] != samples[1]["x"].shape[0]
        assert all(sample["brain_areas"] for sample in samples)
        assert not batch["channel_mask"][0, -1]


def test_native_source_cache_tracks_recording_changes(native_pool, tmp_path):
    cfg, path = native_pool
    add_sources(cfg)
    cache = str(tmp_path / "sources")
    first = prepare(cfg, source_cache=cache)
    first_ids = {str(p.relative_to(cache)) for p in Path(cache).rglob("*.pkl")}
    assert len(first_ids) == 2
    original = first["train_split"][0]["x"].copy()
    del first
    gc.collect()
    second = prepare(cfg, source_cache=cache)
    np.testing.assert_array_equal(second["train_split"][0]["x"], original)
    del second
    gc.collect()
    with h5py.File(path, "r+") as handle:
        handle["seeg_data/data"][500, 0] += 1
    third = prepare(cfg, source_cache=cache)
    assert (
        len({str(p.relative_to(cache)) for p in Path(cache).rglob("*.pkl")} - first_ids)
        == 1
    )
    assert third["metadata"]["uses_train_sources"]


def test_removed_waveform_preset_rejected_for_training_source(native_pool):
    cfg, _ = native_pool
    add_sources(cfg)
    cfg.dataset.train_sources[0].preprocessor = "wav_hpf_robust_1000to500Hz"
    with pytest.raises(ValueError, match="temporal_block_filter"):
        validate_eval_config(cfg)


def test_source_without_main_donors_is_skipped(native_pool):
    cfg, _ = native_pool
    add_sources(cfg)
    path = Path(cfg.paths.decodable_subject_sessions_dir) / "berezutskayapippi2022.json"
    data = json.loads(path.read_text())
    data["tasks"]["speech"]["subject_sessions"] = []
    path.write_text(json.dumps(data))
    # An inactive source must not require even a placeholder recording.
    for recording in (Path(cfg.dataset.root) / "berezutskaya_pippi_2022").glob("*.h5"):
        recording.unlink()
    fold = prepare(cfg)
    assert fold["metadata"]["skipped_empty_decodable_train_sources"] == [
        "berezutskayapippi2022"
    ]
    assert {
        r["recording_id"].split("/")[0]
        for r in fold["train_split"].training_window_records()
    } == {"kelesbyd2024"}


@pytest.fixture
def sparse_lite_pool(native_pool):
    cfg, _ = native_pool
    for subject, trial in [(1, 1), (3, 0)]:
        write_recording(
            Path(cfg.dataset.root),
            "neuroprobe_2025",
            f"sub_{subject}_trial{trial:03d}",
            subject,
            2,
            0.5,
            tier="lite",
        )
    cfg.dataset.provider = "neuroprobev2"
    cfg.dataset.dirname = "neuroprobe_2025"
    cfg.dataset.subset_tier = "lite"
    cfg.dataset.test_subject = 1
    cfg.dataset.test_session = 1
    cfg.dataset.regime = "hold-in-session"
    members = dict(
        subject_sessions=["sub1_sess1", "sub3_sess0"],
        subject_session_details=[
            dict(subject_session="sub1_sess1", supported_folds=[0, 1]),
            dict(subject_session="sub3_sess0", supported_folds=[0]),
        ],
    )
    path = Path(cfg.paths.decodable_subject_sessions_dir) / "neuroprobev2.json"
    path.write_text(
        json.dumps(dict(derived_version="1.3.0", tasks=dict(speech=members)))
    )
    return cfg


def pooled_provider(cfg, fold, *, allow_empty=False):
    from imindbench.utils.data_adapter import build_pooled_train_provider

    return build_pooled_train_provider(
        dataset_cfg=cfg.dataset,
        fold_idx=fold,
        allow_empty=allow_empty,
        decodable_subject_sessions_only=True,
        decodable_subject_sessions_dir=cfg.paths.decodable_subject_sessions_dir,
    )


@pytest.mark.parametrize("fold", [0, 1])
def test_main_donors_selected_before_lite_file_validation(sparse_lite_pool, fold):
    from imindbench.utils.pipeline_contracts import build_processed_split_provider

    cfg = sparse_lite_pool
    # An incompatible non-Main eligible file is never opened; the other unused
    # Lite recordings do not exist at all.
    path = Path(cfg.dataset.root) / "neuroprobe_2025/sub_2_trial000.h5"
    with h5py.File(path, "w") as handle:
        handle.create_group("brainset").attrs["derived_version"] = "1.1.2"
    provider = pooled_provider(cfg, fold)
    expected = {"sub_1_trial001", "sub_3_trial000"} if fold == 0 else {"sub_1_trial001"}
    assert set(provider.recording_ids) == expected
    selection = provider.describe_selection()
    assert selection["recording_ids"] == sorted(expected)
    assert selection["recording_filter"] == {
        "name": "decodable_subject_sessions",
        "recording_ids": sorted(expected),
    }
    intervals = provider.get_sampling_intervals()
    for rid in expected:
        subject, trial = rid.removeprefix("sub_").split("_trial")
        cfg.dataset.test_subject, cfg.dataset.test_session = int(subject), int(trial)
        control = build_processed_split_provider(
            dataset_provider="neuroprobev2",
            dataset_cfg=cfg.dataset,
            split="train",
            fold_idx=fold,
            regime="within-session",
        ).get_sampling_intervals()[rid]
        for name in ("start", "end", "label"):
            np.testing.assert_array_equal(
                getattr(intervals[rid], name), getattr(control, name)
            )
    cfg.dataset.test_subject, cfg.dataset.test_session = 1, 1
    for split in ("val", "test"):
        actual = build_processed_split_provider(
            dataset_provider="neuroprobev2",
            dataset_cfg=cfg.dataset,
            split=split,
            fold_idx=fold,
            regime="hold-in-session",
        )
        assert actual.recording_ids == ["sub_1_trial001"]


def test_main_pool_without_windows_only_skips_optional_sources(
    sparse_lite_pool, monkeypatch
):
    from imindbench.datasets.neuroprobe_v2 import NeuroprobeV2

    def no_windows(provider):
        return {
            rid: Interval(start=[], end=[], label=[]) for rid in provider.recording_ids
        }

    monkeypatch.setattr(NeuroprobeV2, "get_sampling_intervals", no_windows)
    cfg = sparse_lite_pool
    with pytest.raises(ValueError, match="no sampled windows"):
        pooled_provider(cfg, 0)
    assert pooled_provider(cfg, 0, allow_empty=True) is None


def test_missing_required_lite_donor_still_fails(sparse_lite_pool):
    cfg = sparse_lite_pool
    (Path(cfg.dataset.root) / "neuroprobe_2025/sub_3_trial000.h5").unlink()
    with pytest.raises(FileNotFoundError, match="sub_3_trial000"):
        pooled_provider(cfg, 0)
    assert pooled_provider(cfg, 1).recording_ids == ["sub_1_trial001"]


def test_incompatible_required_donor_still_fails(sparse_lite_pool):
    cfg = sparse_lite_pool
    with h5py.File(
        Path(cfg.dataset.root) / "neuroprobe_2025/sub_3_trial000.h5", "r+"
    ) as handle:
        handle["brainset"].attrs["derived_version"] = "1.1.2"
    with pytest.raises(ValueError, match="expected brainset.derived_version"):
        pooled_provider(cfg, 0)
    assert pooled_provider(cfg, 1).recording_ids == ["sub_1_trial001"]


def test_missing_main_donor_is_not_silently_dropped_from_full(native_pool):
    cfg, _ = native_pool
    cfg.dataset.regime = "hold-in-session"
    (Path(cfg.dataset.root) / "keles_byd_2024/sub-CS42_ses-P42CSR1.h5").unlink()
    with pytest.raises(FileNotFoundError, match="Required selected donor"):
        pooled_provider(cfg, 0)
    assert pooled_provider(cfg, 1).recording_ids == ["sub-CS41_ses-P41CSR1"]


def test_source_pool_does_not_require_unused_target_anchor(native_pool):
    cfg, _ = native_pool
    add_sources(cfg)
    cfg.dataset.train_sources[1].test_subject = 99
    fold = prepare(cfg)
    assert len(fold["metadata"]["train_source_preprocessor_names"]) == 2


def test_ambiguous_selected_pippi_donor_fails(native_pool):
    cfg, _ = native_pool
    add_sources(cfg)
    write_recording(
        Path(cfg.dataset.root),
        "berezutskaya_pippi_2022",
        "sub-1_ses-iemu_task-film_acq-research_run-1",
        1,
        4,
        0.25,
    )
    with pytest.raises(ValueError, match="Ambiguous selected donor"):
        prepare(cfg)


@pytest.mark.parametrize("model", ["barista", "diver", "popt"])
def test_transfer_requires_explicit_multi_layout_capability(native_pool, model):
    cfg, _ = native_pool
    cfg.dataset.regime = "hold-in-session"
    cfg.model.name = model
    cfg.model.pop("supports_multi_layout")
    with pytest.raises(ValueError, match="supports_multi_layout"):
        validate_eval_config(cfg)
    cfg.model.supports_multi_layout = True
    cfg.model.name = "custom_multi_layout_model"
    validate_eval_config(cfg)


def test_source_presets_resolve_configured_cache_path(
    native_pool, tmp_path, monkeypatch
):
    from imindbench.utils import data_adapter, pipeline_contracts

    cfg, _ = native_pool
    add_sources(cfg)
    cfg.paths.temporal_block_cache_dir = str(tmp_path / "source_blocks")
    presets = tmp_path / "presets"
    presets.mkdir()
    source = OmegaConf.create(OmegaConf.to_container(cfg.preprocessor, resolve=True))
    source.chain[0].cache_dir = "${paths.temporal_block_cache_dir}"
    OmegaConf.save(source, presets / "native_source.yaml")
    monkeypatch.setattr(data_adapter, "_PREPROCESSOR_CONFIG_DIR", presets)
    monkeypatch.setattr(pipeline_contracts, "_PREPROCESSOR_CONFIG_DIR", presets)
    for entry in cfg.dataset.train_sources:
        entry.preprocessor = "native_source"
    fold = prepare(cfg, source_cache=str(tmp_path / "source_cache"))
    assert fold["metadata"]["train_source_preprocessor_names"] == {
        "kelesbyd2024": "native_source",
        "berezutskayapippi2022": "native_source",
    }
    assert (tmp_path / "source_blocks/arrays").is_dir()


@pytest.mark.parametrize(
    "target", ["neuroprobev2", "kelesbyd2024", "berezutskayapippi2022"]
)
def test_multidataset_presets_keep_each_sources_native_filter(target):
    """Changing the target must not change another dataset's notch frequencies."""
    with initialize_config_dir(config_dir=str(launch.CONF_DIR), version_base="1.1"):
        cfg = compose(
            config_name="config",
            overrides=[
                "paths=example",
                f"dataset={target}_multi_dataset_train",
                "model=popt",
                "preprocessor=temporal_block_multi_stft_2048Hz",
            ],
        )
    expected = {
        "neuroprobev2": (2048, [60, 120, 180, 240, 300, 360]),
        "kelesbyd2024": (1000, [60, 120, 180, 240, 300, 360]),
        "berezutskayapippi2022": (2048, [50, 100, 150, 200, 250]),
    }
    for source in cfg.dataset.train_sources:
        with initialize_config_dir(config_dir=str(launch.CONF_DIR), version_base="1.1"):
            preset = compose(
                config_name="config",
                overrides=[
                    "paths=example",
                    "dataset=neuroprobev2",
                    "model=popt",
                    f"preprocessor={source.preprocessor}",
                ],
            )
        stage = preset.preprocessor.chain[0]
        rate, notches = expected[source.provider]
        assert stage.name == "temporal_block_filter"
        assert stage.sampling_rate == rate
        assert list(stage.notch_freqs) == notches
