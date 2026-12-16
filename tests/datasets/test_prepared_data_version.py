"""Release readers reject incompatible saved releases before signal access."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from omegaconf import OmegaConf
from torch_brain.data import ArrayDict, Data, Interval, RegularTimeSeries
from torch_brain.datasets import Dataset

import imindbench
from imindbench.datasets import (
    BerezutskayaPippi2022,
    KelesBYD2024,
    Neuroprobe2025,
    NeuroprobeV2,
)
from imindbench.pipeline.temporal_split import (
    generate_temporal_folds,
    temporal_metadata,
)
from imindbench.utils import data_adapter
from imindbench.utils.pipeline_contracts import build_processed_split_provider


@pytest.fixture(
    params=[
        (Neuroprobe2025, "neuroprobe_2025", "sub_1_trial001", "sub_2_trial000"),
        (NeuroprobeV2, "neuroprobe_2025", "sub_1_trial001", "sub_2_trial000"),
        (
            KelesBYD2024,
            "keles_byd_2024",
            "sub-CS41_ses-P41CSR1",
            "sub-CS42_ses-P42CSR1",
        ),
        (
            BerezutskayaPippi2022,
            "berezutskaya_pippi_2022",
            "sub-01_ses-iemu_task-film_acq-clinical_run-1",
            "sub-02_ses-iemu_task-film_acq-clinical_run-1",
        ),
    ],
    ids=["legacy-neuroprobe", "neuroprobe-v2", "byd", "pippi"],
)
def reader(request):
    return request.param


def _write_recording(path, *, version="1.3.0"):
    path.parent.mkdir(parents=True, exist_ok=True)
    domain = Interval(start=[0.0], end=[100.0])
    starts = np.arange(0.0, 99.0)
    folds = generate_temporal_folds(
        starts,
        starts + 1,
        np.arange(len(starts)) % 2,
        domain=[0, 100],
        context_width_s=15,
        gap_s=0,
        balance=True,
        rng=np.random.default_rng(42),
    )
    splits, masks = Data(domain=domain), Data()
    for fold, intervals in folds.items():
        for split, interval in intervals.items():
            key = f"full$binary$within_session$speech$fold{fold}${split}"
            setattr(splits, key, interval)
            setattr(masks, key, np.array([True]))
    Data(
        domain=domain,
        brainset=Data(derived_version=version),
        subject=Data(id="1"),
        session=Data(id=path.stem),
        channels=ArrayDict(id=np.array(["A1"]), name=np.array(["A1"])),
        seeg_data=RegularTimeSeries(data=np.arange(800)[:, None], sampling_rate=8.0),
        temporal_splits_json=json.dumps(
            temporal_metadata([0, 100], context_width_s=15, gap_s=0)
        ),
        splits=splits,
        channel_splits=masks,
    ).save(path)


def _unexpected_initialization(*args, **kwargs):
    pytest.fail("Invalid release reached generic dataset initialization")


@pytest.mark.parametrize("keep_files_open", [False, True])
def test_current_release_accepts_metadata_without_mutation(
    tmp_path, reader, keep_files_open
):
    cls, dirname, rid, _ = reader
    path = tmp_path / dirname / f"{rid}.h5"
    _write_recording(path)
    before = path.read_bytes()
    dataset = cls(root=tmp_path, recording_ids=[rid], keep_files_open=keep_files_open)
    assert dataset.recording_ids == [rid]
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "corruption",
    [
        "missing-group",
        "wrong-group",
        "missing-version",
        "1.1.2",
        "1.2.0",
        "1.1.0",
        "integer",
        "bytes",
        "array",
    ],
)
def test_invalid_release_fails_before_initialization(
    tmp_path, reader, corruption, monkeypatch
):
    cls, dirname, rid, _ = reader
    path = tmp_path / dirname / f"{rid}.h5"
    _write_recording(path)
    with h5py.File(path, "r+") as handle:
        if corruption == "missing-group":
            del handle["brainset"]
        elif corruption == "wrong-group":
            del handle["brainset"]
            handle.create_dataset("brainset", data=[1])
        elif corruption == "missing-version":
            del handle["brainset"].attrs["derived_version"]
        else:
            value = {
                "integer": 112,
                "bytes": np.bytes_("1.3.0"),
                "array": np.array(["1.3.0"], dtype="S5"),
            }.get(corruption, corruption)
            handle["brainset"].attrs["derived_version"] = value
    before = path.read_bytes()
    monkeypatch.setattr(Dataset, "__init__", _unexpected_initialization)
    with pytest.raises(ValueError, match=r"brainset\.derived_version") as error:
        cls(root=tmp_path, recording_ids=[rid])
    assert str(path) in str(error.value)
    assert "1.3.0" in str(error.value)
    assert path.read_bytes() == before


def test_every_selected_recording_is_checked_before_initialization(
    tmp_path, reader, monkeypatch
):
    cls, dirname, first, second = reader
    _write_recording(tmp_path / dirname / f"{first}.h5")
    wrong = tmp_path / dirname / f"{second}.h5"
    _write_recording(wrong, version="1.1.2")
    monkeypatch.setattr(Dataset, "__init__", _unexpected_initialization)
    with pytest.raises(ValueError, match=str(wrong)):
        cls(root=tmp_path, recording_ids=[first, second])


def test_provider_selection_checks_donors_but_not_unselected_files(tmp_path):
    target, donor = "sub-CS41_ses-P41CSR1", "sub-CS42_ses-P42CSR1"
    _write_recording(tmp_path / "keles_byd_2024" / f"{target}.h5")
    _write_recording(tmp_path / "keles_byd_2024" / f"{donor}.h5", version="1.1.2")
    cfg = OmegaConf.load(
        Path(imindbench.__file__).parent / "conf/dataset/kelesbyd2024.yaml"
    )
    cfg.root = str(tmp_path)
    provider = build_processed_split_provider(
        dataset_provider="kelesbyd2024",
        dataset_cfg=cfg,
        split="train",
        fold_idx=0,
        regime="within-session",
    )
    assert provider.recording_ids == [target]
    with pytest.raises(ValueError, match=donor):
        build_processed_split_provider(
            dataset_provider="kelesbyd2024",
            dataset_cfg=cfg,
            split="train",
            fold_idx=0,
            regime="hold-in-session",
        )


def test_mixed_train_sources_fail_before_waveforms_or_fitting(tmp_path, monkeypatch):
    _write_recording(tmp_path / "keles_byd_2024/sub-CS41_ses-P41CSR1.h5")
    wrong = (
        tmp_path
        / "berezutskaya_pippi_2022/sub-01_ses-iemu_task-film_acq-clinical_run-1.h5"
    )
    _write_recording(wrong, version="1.1.2")
    cfg = OmegaConf.load(
        Path(imindbench.__file__).parent / "conf/dataset/kelesbyd2024.yaml"
    )
    cfg.root = str(tmp_path)
    cfg.train_sources = [
        {
            "provider": "berezutskayapippi2022",
            "root": str(tmp_path),
            "dirname": "berezutskaya_pippi_2022",
            "subset_tier": "full",
            "test_subject": 1,
            "test_session": 1,
            "regime": "hold-in-session",
        }
    ]

    def unexpected(*args, **kwargs):
        pytest.fail("Mixed release reached waveform reading or preprocessing")

    monkeypatch.setattr(data_adapter, "read_recording_window", unexpected)

    class Preprocessor:
        fit_split = unexpected

    with pytest.raises(ValueError, match=str(wrong)):
        data_adapter.build_neuroprobe_torch_fold(
            cfg,
            Preprocessor(),
            fold_idx=0,
            seed=42,
            require_coords=False,
            needs_pool=False,
        )
