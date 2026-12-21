# Temporal reader tests relocated from TorchBrain 559c81b; Apache-2.0.
import gc
import json
import os

import h5py
import numpy as np
import pytest
from torch_brain.data import ArrayDict, Data, Interval, RegularTimeSeries

import imindbench.datasets.temporal as mixin_module
from imindbench.datasets import BerezutskayaPippi2022, KelesBYD2024, NeuroprobeV2
from imindbench.datasets.temporal import (
    TemporalBlockDatasetMixin,
    recording_fingerprint,
)
from imindbench.pipeline.temporal_split import (
    generate_temporal_folds,
    temporal_metadata,
)


@pytest.fixture(
    params=[
        (NeuroprobeV2, "neuroprobe_2025", "sub_1_trial001", 1, 1),
        (KelesBYD2024, "keles_byd_2024", "sub-CS41_ses-P41CSR1", 41, 1),
        (
            BerezutskayaPippi2022,
            "berezutskaya_pippi_2022",
            "sub-01_ses-iemu_task-film_acq-clinical_run-1",
            1,
            1,
        ),
    ],
    ids=["neuroprobe", "byd", "pippi"],
)
def native_recording(tmp_path, request):
    """Small real H5 recording shared by provider and immutable-selection checks."""
    provider, dirname, rid, subject, session = request.param
    domain = Interval(start=[0.0], end=[100.0])
    starts = np.arange(0.1, 99, 0.5)
    labels = np.arange(len(starts)) % 2
    metadata = temporal_metadata([0, 100], context_width_s=9, gap_s=1)
    folds = generate_temporal_folds(
        starts,
        starts + 1,
        labels,
        domain=[0, 100],
        context_width_s=9,
        gap_s=1,
        balance=True,
        rng=np.random.default_rng(42),
    )
    splits, masks = Data(domain=domain), Data()
    for task in ("speech", "volume"):
        for fold in (0, 1):
            for split, interval in folds[fold].items():
                key = f"full$binary$within_session${task}$fold{fold}${split}"
                setattr(splits, key, interval)
                setattr(masks, key, np.ones(2, dtype=bool))
    data = Data(
        domain=domain,
        brainset=Data(id=dirname, derived_version="1.3.0"),
        session=Data(id=rid),
        subject=Data(id=str(subject)),
        seeg_data=RegularTimeSeries(
            sampling_rate=100.0, data=np.zeros((10000, 2), dtype=np.float32)
        ),
        channels=ArrayDict(id=np.array(["a", "b"]), name=np.array(["a", "b"])),
        splits=splits,
        channel_splits=masks,
        temporal_splits_json=json.dumps(metadata),
    )
    path = tmp_path / dirname / f"{rid}.h5"
    path.parent.mkdir()
    with h5py.File(path, "w") as handle:
        data.to_hdf5(handle)
        handle["seeg_data"].attrs.update(unit="uV", scale_to_uV=1.0)
        assert "signal_identity" not in handle.attrs
    return provider, path, rid, subject, session, folds, metadata


@pytest.mark.parametrize("legacy_marker", ["shared-temporal-v1", "shared-temporal-v2"])
def test_reader_rejects_legacy_data_even_with_current_boundaries(
    native_recording, legacy_marker
):
    _, path, _, _, _, _, _ = native_recording
    with h5py.File(path, "r+") as handle:
        handle["brainset"].attrs["derived_version"] = "1.2.0"
        metadata = json.loads(handle.attrs["temporal_splits_json"])
        metadata["protocol"] = legacy_marker
        handle.attrs["temporal_splits_json"] = json.dumps(metadata)
    with pytest.raises(ValueError, match=r"derived_version=1\.3\.0.*Reprepare"):
        TemporalBlockDatasetMixin.read_temporal_selection(
            path, "full$binary$within_session$speech$fold0$train"
        )


@pytest.mark.parametrize(
    "corruption",
    ["missing_group", "missing_version", "old_cuts", "legacy_marker", "release_mirror"],
)
def test_reader_requires_single_data_release_and_actual_bounds(
    native_recording, corruption
):
    _, path, _, _, _, _, _ = native_recording
    with h5py.File(path, "r+") as handle:
        metadata = json.loads(handle.attrs["temporal_splits_json"])
        if corruption == "missing_group":
            del handle["brainset"]
        elif corruption == "missing_version":
            del handle["brainset"].attrs["derived_version"]
        elif corruption == "old_cuts":
            metadata["blocks"]["0"]["val"] = [0, 25]
        elif corruption == "legacy_marker":
            metadata["protocol"] = "shared-temporal-v2"
        else:
            metadata["derived_version"] = "1.3.0"
        handle.attrs["temporal_splits_json"] = json.dumps(metadata)
    message = (
        "Missing brainset.derived_version"
        if corruption.startswith("missing")
        else "temporal boundaries differ"
        if corruption == "old_cuts"
        else "duplicate release identity"
    )
    with pytest.raises(ValueError, match=message):
        TemporalBlockDatasetMixin.read_temporal_selection(
            path, "full$binary$within_session$speech$fold0$train"
        )


def test_real_provider_roundtrip(native_recording):
    provider, path, rid, subject, session, folds, metadata = native_recording
    for fold in (0, 1):
        for split in ("train", "val", "test"):
            ds = provider(
                root=str(path.parent.parent),
                subset_tier="full",
                test_subject=subject,
                test_session=session,
                task="speech",
                split=split,
                fold=fold,
            )
            selected = ds.get_sampling_intervals()[rid]
            np.testing.assert_array_equal(selected.start, folds[fold][split].start)
            summary = ds.describe_selection()
            assert summary["derived_version"] == "1.3.0"
            assert summary["temporal_recording_fingerprints"] == {
                rid: recording_fingerprint(path)
            }
            assert "temporal_protocol" not in summary
            assert "protocol" not in metadata and "derived_version" not in metadata
            block = ds.get_temporal_block(rid)
            assert block["derived_version"] == "1.3.0"
            assert "signal_identity" not in block
            assert block["recording_path"] == str(path)
            assert block["recording_fingerprint"] == recording_fingerprint(path)
            assert block["bounds"] == list(metadata["blocks"][str(fold)][split])
    key = "full$binary$within_session$speech$fold0$train"
    first = TemporalBlockDatasetMixin.read_temporal_selection(path, key)
    del ds, selected
    gc.collect()
    # Older files may carry stale hashes; neither hashes nor signal values define selection.
    with h5py.File(path, "r+") as handle:
        handle.attrs["signal_identity"] = "legacy-signal-hash"
        handle["seeg_data/data"][0, 0] = 123.0
    legacy = TemporalBlockDatasetMixin.read_temporal_selection(path, key)
    assert legacy["selection_digest"] == first["selection_digest"]
    assert legacy["recording_fingerprint"] != first["recording_fingerprint"]
    assert "signal_identity" not in legacy
    with h5py.File(path, "r+") as handle:
        handle["splits"][key]["label"][0] = 1 - handle["splits"][key]["label"][0]
    second = TemporalBlockDatasetMixin.read_temporal_selection(path, key)
    assert first["selection_digest"] != second["selection_digest"]
    with h5py.File(path, "r+") as handle:
        handle["splits"][key]["start"][0] = 0
        handle["splits"][key]["end"][0] = 1
    with pytest.raises(ValueError, match="cross temporal"):
        TemporalBlockDatasetMixin.read_temporal_selection(path, key)


@pytest.mark.parametrize("first_read", ["describe", "block"])
def test_provider_reuses_immutable_temporal_selection(
    native_recording, monkeypatch, first_read
):
    provider, path, rid, subject, session, _, _ = native_recording
    ds = provider(
        root=str(path.parent.parent),
        subset_tier="full",
        test_subject=subject,
        test_session=session,
        task="speech",
        split="train",
        fold=0,
        keep_files_open=False,
    )
    key = "full$binary$within_session$speech$fold0$train"
    expected = TemporalBlockDatasetMixin.read_temporal_selection(path, key)
    opens = []
    original = h5py.File

    def counted(*args, **kwargs):
        opens.append(args[0])
        return original(*args, **kwargs)

    with monkeypatch.context() as capture:
        capture.setattr(mixin_module.h5py, "File", counted)
        if first_read == "block":
            assert ds.get_temporal_block(rid) == expected
        first = ds.describe_selection()
        assert ds.describe_selection() == first
        assert "temporal_protocol" not in first
        block = ds.get_temporal_block(rid)
        assert block["derived_version"] == "1.3.0"
        assert block == expected
        # Returned mappings remain independent of the captured selection.
        block["bounds"][0] = -999
        block["recording_fingerprint"]["size"] = -1
        first["temporal_recording_fingerprints"][rid]["size"] = -2
        assert ds.get_temporal_block(rid) == expected
        assert ds.describe_selection()["temporal_recording_fingerprints"] == {
            rid: recording_fingerprint(path)
        }
        assert opens == [path]

    before = path.stat()
    with h5py.File(path, "r+") as handle:
        handle.attrs["revision"] = 1
    # Ensure a distinct revision even on filesystems with coarse write timestamps.
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    with pytest.raises(RuntimeError, match="changed after capturing temporal metadata"):
        ds.describe_selection()
    with pytest.raises(RuntimeError, match="changed after capturing temporal metadata"):
        ds.get_temporal_block(rid)


def test_cached_temporal_selection_rejects_deleted_source(native_recording):
    _, path, _, _, _, _, _ = native_recording
    cache = {}
    key = "full$binary$within_session$speech$fold0$train"
    TemporalBlockDatasetMixin.read_temporal_selection(path, key, cache=cache)
    path.unlink()
    with pytest.raises(RuntimeError, match="changed after capturing temporal metadata"):
        TemporalBlockDatasetMixin.read_temporal_selection(path, key, cache=cache)


def test_explicit_recording_mode_preserves_channel_hooks_without_temporal_selection(
    native_recording,
):
    provider, path, rid, subject, _, _, _ = native_recording
    ds = provider(
        root=str(path.parent.parent),
        recording_ids=[rid],
        keep_files_open=False,
    )
    assert isinstance(ds, TemporalBlockDatasetMixin)
    assert ds.get_channel_ids() == [f"{subject}/a", f"{subject}/b"]
    assert ds.describe_temporal_selection() == {}
    assert "derived_version" not in ds.describe_selection()
    with pytest.raises(ValueError, match="active split-selected recording"):
        ds.get_temporal_block(rid)


def test_provider_rejects_historical_writer_release_before_initialization(
    native_recording, monkeypatch
):
    provider, path, _, subject, session, _, _ = native_recording
    with h5py.File(path, "r+") as handle:
        del handle.attrs["temporal_splits_json"]
        handle["brainset"].attrs["derived_version"] = "1.1.1"

    def unexpected(*args, **kwargs):
        pytest.fail("Wrong release reached generic dataset initialization")

    monkeypatch.setattr("torch_brain.datasets.Dataset.__init__", unexpected)
    with pytest.raises(ValueError, match="expected brainset.derived_version='1.3.0'"):
        provider(
            root=str(path.parent.parent),
            subset_tier="full",
            test_subject=subject,
            test_session=session,
            task="speech",
            split="train",
            fold=0,
            keep_files_open=False,
        )


@pytest.mark.parametrize(
    "native_recording",
    [(KelesBYD2024, "keles_byd_2024", "sub-CS41_ses-P41CSR1", 41, 1)],
    indirect=True,
    ids=["byd"],
)
@pytest.mark.parametrize(
    "task,retired_task",
    [("speech", "speech"), ("onset", "sentence_onset"), ("word_head_pos", "word_head")],
)
def test_byd_rejects_retired_root_selectors_on_canonical_file(
    native_recording, task, retired_task
):
    provider, path, _, subject, session, _, _ = native_recording
    with h5py.File(path, "r+") as handle:
        del handle.attrs["temporal_splits_json"]
        for fold in (0, 1):
            for split in ("train", "val", "test"):
                selector = f"full$binary$within_session$speech$fold{fold}${split}"
                retired = f"binary_{retired_task}_fold{fold}_{split}"
                handle.move(f"splits/{selector}", retired)
                handle.move(
                    f"channel_splits/{selector}", f"channels/included_{retired}"
                )
        del handle["splits"]
        del handle["channel_splits"]
    ds = provider(
        root=str(path.parent.parent),
        subset_tier="full",
        test_subject=subject,
        test_session=session,
        task=task,
        split="train",
        fold=0,
        keep_files_open=False,
    )
    with pytest.raises(
        KeyError, match="Missing required benchmark selector attributes"
    ):
        ds.get_sampling_intervals()


@pytest.mark.parametrize(
    "native_recording",
    [(KelesBYD2024, "keles_byd_2024", "sub-CS41_ses-P41CSR1", 41, 1)],
    indirect=True,
    ids=["byd"],
)
@pytest.mark.parametrize("corruption", ["reversed_window", "label_length"])
def test_native_reader_rejects_malformed_window_arrays(native_recording, corruption):
    _, path, _, _, _, _, _ = native_recording
    key = "full$binary$within_session$speech$fold0$val"
    with h5py.File(path, "r+") as handle:
        group = handle["splits"][key]
        if corruption == "reversed_window":
            # Keep the malformed target inside its block, so containment alone passes.
            index = len(group["start"]) // 2
            group["end"][index] = group["start"][index] - 1
        else:
            labels = group["label"][:-1]
            del group["label"]
            group["label"] = labels
    with pytest.raises(ValueError, match="finite positive-duration windows"):
        TemporalBlockDatasetMixin.read_temporal_selection(path, key)
