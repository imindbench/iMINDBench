"""Exercise real provider/H5 -> block cache -> fitted prepared-fold cache."""

import gc
import json
import multiprocessing
from pathlib import Path

import h5py
import numpy as np
import pytest
from omegaconf import OmegaConf
from torch_brain.data import ArrayDict, Data, Interval, RegularTimeSeries

from imindbench.pipeline.temporal_split import (
    MOVIE_DERIVED_VERSION,
    generate_temporal_folds,
    temporal_metadata,
)
from imindbench.preprocessors import build_preprocessor
from imindbench.preprocessors.time_domain_filter_preprocessor import (
    TimeDomainFilterPreprocessor,
)
from imindbench.utils.data_adapter import build_neuroprobe_torch_fold


@pytest.fixture
def recording(tmp_path):
    rid = "sub-CS41_ses-P41CSR1"
    path = tmp_path / "keles_byd_2024" / f"{rid}.h5"
    path.parent.mkdir()
    starts = np.arange(0.1, 99, 0.5)
    labels = np.arange(len(starts)) % 2
    domain = Interval(start=[0.0], end=[100.0])
    splits, masks = Data(domain=domain), Data()
    for task in ("speech", "volume"):
        for fold in (0, 1):
            for split in ("train", "val", "test"):
                key = f"full$binary$within_session${task}$fold{fold}${split}"
                setattr(
                    splits, key, Interval(start=starts, end=starts + 1, label=labels)
                )
                setattr(masks, key, np.ones(2, dtype=bool))
    values = np.random.default_rng(2).normal(size=(10000, 2)).astype(np.float32)
    data = Data(
        domain=domain,
        brainset=Data(derived_version=MOVIE_DERIVED_VERSION),
        session=Data(id=rid),
        subject=Data(id="41"),
        seeg_data=RegularTimeSeries(sampling_rate=100.0, data=values),
        channels=ArrayDict(id=np.array(["a", "b"]), name=np.array(["a", "b"])),
        splits=splits,
        channel_splits=masks,
    )
    for axis in ("r", "a", "s"):
        setattr(data.channels, f"coord_byd_mni152_{axis}", np.array([1.0, 2.0]))
    with h5py.File(path, "w") as handle:
        data.to_hdf5(handle)
        handle["seeg_data"].attrs["unit"] = "uV"
        handle["seeg_data"].attrs["scale_to_uV"] = 1.0
    cfg = OmegaConf.create(
        dict(
            root=str(tmp_path),
            dirname="keles_byd_2024",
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
    filt = dict(
        name="temporal_block_filter",
        sampling_rate=100,
        notch_freqs=[20],
        notch_zero_phase=True,
        high_pass_hz=0.5,
        high_pass_zero_phase=True,
        cache_dir=str(tmp_path / "blocks"),
        channel_batch_size=1,
    )

    def prepare(seed=42, gap_s=0):
        # Close providers before calling this fixture helper: prepared inputs are immutable during runs.
        metadata = temporal_metadata([0, 100], context_width_s=1, gap_s=gap_s)
        with h5py.File(path, "r+") as handle:
            for task in ("speech", "volume"):
                folds = generate_temporal_folds(
                    starts,
                    starts + 1,
                    labels,
                    domain=[0, 100],
                    gap_s=gap_s,
                    balance=True,
                    rng=np.random.default_rng(seed),
                )
                for fold, splits in folds.items():
                    for split, interval in splits.items():
                        key = f"full$binary$within_session${task}$fold{fold}${split}"
                        del handle["splits"][key]
                        interval.to_hdf5(handle["splits"].create_group(key))
            handle.attrs["temporal_splits_json"] = json.dumps(metadata)

    prepare()
    return cfg, filt, values, path, prepare


def build(cfg, filt, *, final_cache=False, standardize=False):
    stages = [filt]
    if standardize:
        stages.append(dict(name="standardize", mode="per_channel_samples_time_pooled"))
    pre_cfg = OmegaConf.create(dict(chain=stages))
    return build_neuroprobe_torch_fold(
        cfg,
        build_preprocessor(pre_cfg),
        preprocessor_cfg=pre_cfg,
        fold_idx=0,
        seed=42,
        require_coords=False,
        needs_pool=False,
        preprocessed_split_cache_enabled=final_cache,
        preprocessed_split_cache_dir=str(Path(cfg.root) / "prepared"),
    )


def test_direct_parity_reuse_and_prepared_cache(recording, monkeypatch):
    cfg, filt, values, _, prepare = recording
    fold = build(cfg, filt)
    selection = fold["metadata"]["temporal_selection"]
    assert selection["derived_version"] == "1.3.0"
    assert "temporal_protocol" not in selection
    direct = TimeDomainFilterPreprocessor(filt).filter_array(values[5000:].T)
    for sample in fold["train_split"]:
        i = round(sample["window_start_sec"] * 100) - 5000
        np.testing.assert_array_equal(sample["x"], direct[:, i : i + 100])
    files = list(Path(filt["cache_dir"]).rglob("*.npy"))
    assert len(files) == 3
    array = fold["train_split"].block_reader.blocks[
        next(iter(fold["train_split"].block_reader.blocks))
    ][0]
    assert isinstance(array, np.memmap) and not array.flags.writeable
    before = {p: p.stat().st_mtime_ns for p in files}

    def fail(*args, **kwargs):
        raise AssertionError("Unexpected recomputation")

    monkeypatch.setattr(TimeDomainFilterPreprocessor, "filter_array", fail)
    cfg.task = "volume"
    del fold, sample
    gc.collect()
    prepare(seed=24)
    warm = build(cfg, filt, final_cache=True, standardize=True)
    assert {p: p.stat().st_mtime_ns for p in files} == before
    from imindbench.utils.temporal_block_cache import TemporalBlockReader

    monkeypatch.setattr(TemporalBlockReader, "read", fail)
    cached = build(cfg, filt, final_cache=True, standardize=True)
    for split in ("train", "val", "test"):
        for a, b in zip(warm[f"{split}_split"], cached[f"{split}_split"], strict=True):
            np.testing.assert_array_equal(a["x"], b["x"])


@pytest.mark.parametrize("invalid", ["bounds", "support"])
def test_current_version_still_rejects_invalid_temporal_contents(recording, invalid):
    cfg, filt, _, path, _ = recording
    with h5py.File(path, "r+") as handle:
        if invalid == "bounds":
            metadata = json.loads(handle.attrs["temporal_splits_json"])
            metadata["blocks"]["0"]["train"] = [60.0, 50.0]
            handle.attrs["temporal_splits_json"] = json.dumps(metadata)
        else:
            key = "full$binary$within_session$speech$fold0$train"
            handle["splits"][key]["start"][0] = 49.0
            handle["splits"][key]["end"][0] = 50.0
    with pytest.raises(ValueError, match="temporal (block|support|boundaries)"):
        build(cfg, filt)
    assert not list(Path(filt["cache_dir"]).rglob("*.npy"))


def test_heldout_signal_cannot_affect_train(recording):
    cfg, filt, _, path, prepare = recording
    first = build(cfg, filt, standardize=True)
    train = [sample["x"].copy() for sample in first["train_split"]]
    test = [sample["x"].copy() for sample in first["test_split"]]
    del first
    gc.collect()
    with h5py.File(path, "r+") as handle:
        handle["seeg_data/data"][:5000] *= 100
    prepare()
    second = build(cfg, filt, standardize=True)
    for before, after in zip(train, second["train_split"], strict=True):
        np.testing.assert_array_equal(before, after["x"])
    assert any(
        not np.array_equal(before, after["x"])
        for before, after in zip(test, second["test_split"], strict=True)
    )


def test_regular_grid_does_not_materialize_recording_timestamps(recording, monkeypatch):
    cfg, filt, _, _, _ = recording

    def unexpected_timestamps(self):
        raise AssertionError(
            "Regular block reads must use their implicit sampling grid"
        )

    monkeypatch.setattr(
        RegularTimeSeries, "timestamps", property(unexpected_timestamps)
    )
    fold = build(cfg, filt)
    assert fold["train_split"][0]["x"].shape == (2, 100)
    assert len(list(Path(filt["cache_dir"]).rglob("*.npy"))) == 3


def test_signal_hash_is_lazy_and_shared_across_tasks(recording, monkeypatch):
    from imindbench.utils import temporal_block_cache

    cfg, filt, _, path, _ = recording
    with h5py.File(path, "r") as handle:
        assert "signal_identity" not in handle.attrs
    assert not Path(filt["cache_dir"]).exists()
    original = temporal_block_cache._signal_identity
    scans = []

    def counted(handle):
        scans.append(handle.filename)
        return original(handle)

    monkeypatch.setattr(temporal_block_cache, "_signal_identity", counted)
    first = build(cfg, filt)
    assert len(scans) == 1
    del first
    gc.collect()
    cfg.task = "volume"
    build(cfg, filt)
    assert len(scans) == 1
    assert len(list(Path(filt["cache_dir"]).rglob("*.sha256"))) == 1


def test_signal_edit_invalidates_blocks_and_prepared_features(recording):
    cfg, filt, _, path, _ = recording
    # Stored hash attributes cannot override the signal content identity.
    with h5py.File(path, "r+") as handle:
        handle.attrs["signal_identity"] = "stale-preparation-hash"
    first = build(cfg, filt, final_cache=True)
    before = first["train_split"][0]["x"].copy()
    del first
    gc.collect()
    with h5py.File(path, "r+") as handle:
        handle["seeg_data/data"][5000:] *= 2
    second = build(cfg, filt, final_cache=True)
    np.testing.assert_array_equal(second["train_split"][0]["x"], before * 2)
    assert len(list(Path(filt["cache_dir"]).rglob("*.npy"))) == 6
    with h5py.File(path, "r") as handle:
        assert handle.attrs["signal_identity"] == "stale-preparation-hash"


def test_filter_change_and_channel_batching(recording):
    cfg, filt, _, _, _ = recording
    first = build(cfg, filt)
    changed = build(cfg, dict(filt, notch_freqs=[30], channel_batch_size=2))
    assert not np.array_equal(
        first["train_split"][0]["x"], changed["train_split"][0]["x"]
    )
    assert len(list(Path(filt["cache_dir"]).rglob("*.npy"))) == 6
    batched = build(
        cfg, dict(filt, channel_batch_size=2, cache_dir=filt["cache_dir"] + "_batch2")
    )
    np.testing.assert_array_equal(
        first["train_split"][0]["x"], batched["train_split"][0]["x"]
    )


def test_read_only_miss_fails(recording):
    cfg, filt, _, _, _ = recording
    with pytest.raises(RuntimeError, match="missing items"):
        build(cfg, dict(filt, cache_mode="read-only"))


def test_failed_filter_does_not_publish_partial_arrays(recording, monkeypatch):
    cfg, filt, _, _, _ = recording
    original = TimeDomainFilterPreprocessor.filter_array

    def fail(*args):
        raise RuntimeError("interrupted filter")

    monkeypatch.setattr(TimeDomainFilterPreprocessor, "filter_array", fail)
    with pytest.raises(RuntimeError, match="interrupted filter"):
        build(cfg, filt)
    assert not list(Path(filt["cache_dir"]).rglob("*.npy"))
    monkeypatch.setattr(TimeDomainFilterPreprocessor, "filter_array", original)
    build(cfg, filt)
    assert len(list(Path(filt["cache_dir"]).rglob("*.npy"))) == 3


def test_concurrent_cold_jobs_compute_each_block_once(recording, monkeypatch):
    cfg, filt, _, _, _ = recording
    filt["channel_batch_size"] = 2
    marker = Path(cfg.root) / "calls.txt"
    original = TimeDomainFilterPreprocessor.filter_array
    from imindbench.utils import temporal_block_cache

    hash_marker = Path(cfg.root) / "hash_calls.txt"
    original_hash = temporal_block_cache._signal_identity

    def counted_hash(handle):
        with hash_marker.open("a") as stream:
            stream.write("hash\n")
        return original_hash(handle)

    def counted(self, values):
        with marker.open("a") as handle:
            handle.write("filter\n")
        return original(self, values)

    monkeypatch.setattr(TimeDomainFilterPreprocessor, "filter_array", counted)
    monkeypatch.setattr(temporal_block_cache, "_signal_identity", counted_hash)
    ctx = multiprocessing.get_context("fork")
    jobs = [ctx.Process(target=build, args=(cfg, filt)) for _ in range(2)]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join(timeout=20)
        assert job.exitcode == 0
    assert marker.read_text().splitlines() == ["filter"] * 3
    assert hash_marker.read_text().splitlines() == ["hash"]


def test_boundary_and_channel_order_are_cache_identity(recording):
    cfg, filt, _, path, prepare = recording
    fold = build(cfg, filt)
    ds = fold["train_split"]
    rid = ds.provider.recording_ids[0]
    sample = ds[0]
    from imindbench.utils.temporal_block_cache import TemporalBlockReader

    reader = TemporalBlockReader(
        ds.provider, build_preprocessor(OmegaConf.create(filt)), "ceil"
    )
    reversed_x = reader.read(
        rid,
        ds.provider.get_recording(rid),
        [1, 0],
        sample["window_start_sec"],
        sample["window_end_sec"],
    )
    np.testing.assert_array_equal(reversed_x, sample["x"][::-1])
    assert len(list(Path(filt["cache_dir"]).rglob("*.npy"))) == 4
    del reader, ds, fold
    gc.collect()
    prepare(gap_s=2)
    build(cfg, filt)
    assert len(list(Path(filt["cache_dir"]).rglob("*.npy"))) == 7
