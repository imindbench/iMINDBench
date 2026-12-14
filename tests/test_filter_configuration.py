"""Filter settings must match execution, exported metadata, and cache reuse."""

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf
from scipy import signal

from imindbench.preprocessors import build_preprocessor
from imindbench.utils import data_adapter
from imindbench.utils.logging_utils import (
    build_internal_eval_result,
    build_public_export_result,
    save_results,
)

CONF = Path(__file__).resolve().parents[1] / "imindbench/conf/preprocessor"
SHARED_FILTERS = {"time_domain_filter", "temporal_block_filter"}
FILTER_PRESETS = [
    path
    for path in sorted(CONF.glob("*.yaml"))
    if any(stage.name in SHARED_FILTERS for stage in OmegaConf.load(path).chain)
]


@pytest.mark.parametrize("stage", sorted(SHARED_FILTERS))
@pytest.mark.parametrize(
    "value,error",
    [
        (None, TypeError),
        (True, TypeError),
        ("0.5", TypeError),
        (-0.5, ValueError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (500, ValueError),
        (501, ValueError),
    ],
)
def test_invalid_high_pass_fails_at_filter_construction(stage, value, error, tmp_path):
    with pytest.raises(error, match="high_pass_hz"):
        build_preprocessor(
            OmegaConf.create(
                dict(
                    name=stage,
                    sampling_rate=1000,
                    high_pass_hz=value,
                    cache_dir=str(tmp_path),
                )
            )
        )


@pytest.mark.parametrize("sampling_rate", [1000, 2048])
@pytest.mark.parametrize("high_pass_hz", [0.0, 0.5])
@pytest.mark.parametrize(
    "notch_phase,high_pass_phase", [(False, False), (False, True), (True, True)]
)
def test_explicit_defaults_preserve_historical_filtering(
    sampling_rate, high_pass_hz, notch_phase, high_pass_phase
):
    x = np.random.default_rng(0).normal(size=(2, sampling_rate * 2)).astype(np.float32)
    cfg = dict(
        name="time_domain_filter",
        sampling_rate=sampling_rate,
        notch_zero_phase=notch_phase,
        high_pass_zero_phase=high_pass_phase,
    )
    if high_pass_hz:
        cfg["high_pass_hz"] = high_pass_hz
    implicit = build_preprocessor(OmegaConf.create(cfg))
    explicit = build_preprocessor(
        OmegaConf.create(
            dict(**cfg, notch_freqs=[60, 120, 180, 240, 300, 360])
            | {"high_pass_hz": high_pass_hz}
        )
    )
    expected = x.astype(np.float64)
    for frequency in [60, 120, 180, 240, 300, 360]:
        b, a = signal.iirnotch(frequency / (sampling_rate / 2), 30)
        filter_fn = signal.filtfilt if notch_phase else signal.lfilter
        expected = filter_fn(b, a, expected, axis=-1)
    if high_pass_hz:
        sos = signal.butter(
            4, high_pass_hz, btype="highpass", fs=sampling_rate, output="sos"
        )
        filter_fn = signal.sosfiltfilt if high_pass_phase else signal.sosfilt
        expected = filter_fn(sos, expected, axis=-1)
    for pre in (implicit, explicit):
        actual = pre.transform_samples([{"x": x}])[0]["x"]
        np.testing.assert_array_equal(actual, expected.astype(np.float32))
    assert implicit.filter_identity == explicit.filter_identity


@pytest.mark.parametrize("path", FILTER_PRESETS, ids=lambda path: path.stem)
def test_bundled_filter_settings_survive_result_export(path, tmp_path):
    root = OmegaConf.create(
        dict(
            preprocessor=OmegaConf.load(path),
            paths=dict(
                brainbert_checkpoint="/tmp/brainbert.pt",
                temporal_block_cache_dir=str(tmp_path / "blocks"),
            ),
            model=dict(device="cpu"),
        )
    )
    cfg = root.preprocessor
    stage = next(stage for stage in cfg.chain if stage.name in SHARED_FILTERS)
    pre = build_preprocessor(stage)
    internal = build_internal_eval_result(
        provider="neuroprobev2",
        task="speech",
        regime="within-session",
        subject_id=1,
        trial_id=1,
        model_name="logistic",
        preprocess_type="chain",
        preprocess_parameters=OmegaConf.to_container(cfg, resolve=True),
        window_slicing_policy={},
        seed=42,
        results_population={},
        subject_load_time=0.0,
        regression_run_time=0.0,
    )
    result = build_public_export_result(
        internal_result=internal,
        author="Test",
        organization="Test",
        organization_url="",
    )
    output = tmp_path / "population_test.json"
    save_results(result, output)
    chain = json.loads(output.read_text())["config"]["preprocess"]["chain"]
    exported = next(stage for stage in chain if stage["name"] in SHARED_FILTERS)
    for key in (
        "notch_freqs",
        "high_pass_hz",
        "notch_zero_phase",
        "high_pass_zero_phase",
    ):
        assert exported[key] == pre.filter_identity[key]


@pytest.mark.parametrize(
    "cache_kind,old_version", [("train_source", 5), ("preprocessed_split", 2)]
)
def test_outer_caches_reject_ignored_notch_settings(tmp_path, cache_kind, old_version):
    # Even a matching config could have been computed with hard-coded 60 Hz notches.
    identity = {
        "preprocessor": {"chain": [{"name": "time_domain_filter", "notch_freqs": [50]}]}
    }
    if cache_kind == "train_source":
        path = tmp_path / "source.pkl"
        data_adapter._save_train_source_cache(
            path,
            identity=identity,
            preprocess_state=None,
            samples=[{"x": np.ones((1, 10))}],
        )
        assert data_adapter._load_train_source_cache(path) is not None
        payload = pickle.loads(path.read_bytes())
        payload["cache_version"] = old_version
        path.write_bytes(pickle.dumps(payload))
        assert data_adapter._load_train_source_cache(path) is None
    else:
        manifest = {
            "cache_version": data_adapter._PREPROCESSED_SPLIT_CACHE_VERSION,
            "identity": identity,
        }
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps(manifest))
        (tmp_path / "preprocess_state.pkl").write_bytes(pickle.dumps(None))
        for split in ("train", "val", "test"):
            (tmp_path / f"{split}.pkl").write_bytes(
                pickle.dumps([{"x": np.ones((1, 10))}])
            )
        assert data_adapter._load_preprocessed_split_cache(tmp_path) is not None
        manifest["cache_version"] = old_version
        path.write_text(json.dumps(manifest))
        assert data_adapter._load_preprocessed_split_cache(tmp_path) is None
