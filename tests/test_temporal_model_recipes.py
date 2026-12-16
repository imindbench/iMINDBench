"""Native H5 -> block filtering -> model-specific waveform inputs."""

import json

import h5py
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from torch_brain.data import ArrayDict, Data, Interval, RegularTimeSeries

from imindbench import launch
from imindbench.pipeline.temporal_split import (
    MOVIE_DERIVED_VERSION,
    generate_temporal_folds,
    temporal_metadata,
)
from imindbench.preprocessors import build_preprocessor
from imindbench.utils.data_adapter import build_neuroprobe_torch_fold


@pytest.mark.parametrize(
    "provider,dirname,rid,subject,rate,recipe_suffix",
    [
        ("neuroprobev2", "neuroprobe_2025", "sub_3_trial000", 3, 2048, "2048"),
        ("kelesbyd2024", "keles_byd_2024", "sub-CS41_ses-P41CSR1", 41, 1000, "1000"),
        (
            "berezutskayapippi2022",
            "berezutskaya_pippi_2022",
            "sub-01_ses-iemu_task-film_acq-clinical_run-1",
            1,
            2048,
            "pippi",
        ),
    ],
)
@pytest.mark.parametrize("model", ["diver", "barista"])
def test_temporal_waveform_recipe_roundtrip(
    tmp_path, provider, dirname, rid, subject, rate, recipe_suffix, model
):
    if recipe_suffix == "pippi":
        recipe = f"pippi_temporal_block_{model}_50hz"
    elif model == "diver":
        recipe = f"temporal_block_diver_{rate}to500Hz"
    else:
        recipe = (
            "temporal_block_barista_2048Hz"
            if rate == 2048
            else "temporal_block_barista_1000to2048Hz"
        )
    with initialize_config_dir(config_dir=str(launch.CONF_DIR), version_base="1.1"):
        cfg = compose(
            config_name="config",
            overrides=[
                "paths=example",
                f"dataset={provider}",
                f"model={model}",
                f"preprocessor={recipe}",
                "experiment=default",
            ],
        )
    cfg.paths.temporal_block_cache_dir = str(tmp_path / "blocks")
    cfg.dataset.root = str(tmp_path)
    cfg.dataset.dirname = dirname
    cfg.dataset.subset_tier = "full"
    cfg.dataset.test_subject = subject
    cfg.dataset.test_session = 0 if provider == "neuroprobev2" else 1
    cfg.dataset.task = "speech"
    assert cfg.preprocessor.chain[0].name == "temporal_block_filter"
    assert cfg.preprocessor.chain[0].notch_freqs[0] == (
        50 if recipe_suffix == "pippi" else 60
    )
    assert all(
        stage.name
        not in {
            "context_window",
            "crop_to_target_window",
            "time_domain_filter",
            "time_domain_filter_diver_style",
        }
        for stage in cfg.preprocessor.chain[1:]
    )

    domain = Interval(start=[0.0], end=[100.0])
    starts = np.arange(0.1, 99, 0.25)
    folds = generate_temporal_folds(
        starts, starts + 1, np.arange(len(starts)) % 2, domain=[0, 100]
    )
    splits, masks = Data(domain=domain), Data()
    for fold, parts in folds.items():
        for split, interval in parts.items():
            key = f"full$binary$within_session$speech$fold{fold}${split}"
            setattr(splits, key, interval)
            setattr(masks, key, np.ones(3, dtype=bool))
    channels = ArrayDict(
        id=np.array(["LOFC1", "LOFC2", "LOFC3"]),
        name=np.array(["LOFC1", "LOFC2", "LOFC3"]),
    )
    if cfg.dataset.brain_area_key is not None:
        setattr(channels, cfg.dataset.brain_area_key, np.repeat("superiortemporal", 3))
    for field in [
        "coord_btb_lip_l",
        "coord_btb_lip_i",
        "coord_btb_lip_p",
        "coord_btb_x",
        "coord_btb_y",
        "coord_btb_z",
        "coord_byd_mni152_r",
        "coord_byd_mni152_a",
        "coord_byd_mni152_s",
        "coord_acpc_x",
        "coord_acpc_y",
        "coord_acpc_z",
    ]:
        setattr(channels, field, np.arange(3, dtype=float))
    recording = Data(
        domain=domain,
        brainset=Data(derived_version=MOVIE_DERIVED_VERSION),
        subject=Data(id=str(subject)),
        session=Data(id=rid),
        channels=channels,
        seeg_data=RegularTimeSeries(
            sampling_rate=rate,
            data=np.random.default_rng(42)
            .normal(size=(100 * rate, 3))
            .astype(np.float32),
        ),
        splits=splits,
        channel_splits=masks,
    )
    path = tmp_path / dirname / f"{rid}.h5"
    path.parent.mkdir()
    with h5py.File(path, "w") as handle:
        recording.to_hdf5(handle)
        handle["seeg_data"].attrs.update(unit="uV", scale_to_uV=1.0)
        handle.attrs["temporal_splits_json"] = json.dumps(temporal_metadata([0, 100]))
    fold = build_neuroprobe_torch_fold(
        cfg.dataset,
        build_preprocessor(cfg.preprocessor),
        preprocessor_cfg=cfg.preprocessor,
        fold_idx=0,
        seed=42,
        require_coords=cfg.model.requires_coords,
        needs_pool=False,
    )
    for split in ["train", "val", "test"]:
        sample = fold[f"{split}_split"][0]
        assert sample["x"].shape == (3, 500 if model == "diver" else 2048)
        assert np.isfinite(sample["x"]).all()
        if model == "barista":
            np.testing.assert_allclose(sample["x"].mean(axis=-1), 0, atol=1e-6)
            np.testing.assert_allclose(sample["x"].std(axis=-1), 1, atol=1e-5)

    full_records = {
        split: fold[f"{split}_split"].training_window_records()
        for split in ("train", "val", "test")
    }
    cfg.dataset.train_sample_fraction = 0.0625
    fractional = build_neuroprobe_torch_fold(
        cfg.dataset,
        build_preprocessor(cfg.preprocessor),
        preprocessor_cfg=cfg.preprocessor,
        fold_idx=0,
        seed=42,
        require_coords=cfg.model.requires_coords,
        needs_pool=False,
    )
    selected = {
        split: fractional[f"{split}_split"].training_window_records()
        for split in ("train", "val", "test")
    }
    assert selected["val"] == full_records["val"]
    assert selected["test"] == full_records["test"]
    assert len(selected["train"]) == int(np.ceil(len(full_records["train"]) / 16))
    assert all(row in full_records["train"] for row in selected["train"])
    assert {row["label"] for row in selected["train"]} == {0, 1}
