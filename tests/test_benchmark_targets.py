"""Default preparation and evaluation use the same subject/session pairs."""

from types import SimpleNamespace

import pytest

from imindbench.pipeline.berezutskaya_pippi_2022 import pipeline as pippi
from imindbench.pipeline.keles_byd_2024 import pipeline as byd
from imindbench.pipeline.neuroprobe_2025 import pipeline as neuroprobe


@pytest.mark.parametrize("full", [False, True])
def test_neuroprobe_manifest_scope(tmp_path, monkeypatch, full):
    flags = ["--full"] if full else []
    monkeypatch.setattr(neuroprobe, "_validate_native_neuroprobe_api", lambda: None)
    monkeypatch.setattr(neuroprobe, "_prepare_neuroprobe_lib", lambda _: None)
    monkeypatch.setattr(neuroprobe, "_ensure_common_assets", lambda *a, **kw: None)
    monkeypatch.setattr(
        neuroprobe,
        "neuroprobe_config",
        SimpleNamespace(NEUROPROBE_FULL_SUBJECT_TRIALS=[(1, 1), (1, 2)]),
        raising=False,
    )
    manifest = neuroprobe.Pipeline.get_manifest(
        tmp_path, neuroprobe.parser.parse_args(flags)
    )
    assert list(manifest.trial_id) == ([1, 2] if full else [1])


@pytest.mark.parametrize("full", [False, True])
def test_pippi_manifest_scope(tmp_path, monkeypatch, full):
    flags = ["--full"] if full else []
    rows = [
        dict(recording_id=f"p{run}", test_subject=9, test_run=run) for run in (1, 2)
    ]
    monkeypatch.setattr(pippi, "_discover_local_manifest_rows", lambda _: rows)
    monkeypatch.setattr(pippi, "_discover_remote_manifest_rows", lambda _: [])
    manifest = pippi.Pipeline.get_manifest(tmp_path, pippi.parser.parse_args(flags))
    assert list(manifest.index) == (["p1", "p2"] if full else ["p2"])


@pytest.mark.parametrize("full", [False, True])
def test_byd_manifest_scope(tmp_path, monkeypatch, full):
    flags = ["--full"] if full else []
    ids = ["sub-CS41_ses-P41CSR1", "sub-CS99_ses-P99CSR1"]
    assets = [
        SimpleNamespace(path=f"{rid}_behavior+ecephys.nwb", download_url="")
        for rid in ids
    ]
    monkeypatch.setattr(byd, "get_nwb_asset_list", lambda _: assets)
    manifest = byd.Pipeline.get_manifest(tmp_path, byd.parser.parse_args(flags))
    assert list(manifest.index) == (ids if full else ids[:1])
