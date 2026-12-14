"""Explicit cached inputs use the same preparation pipeline without discovery."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pynwb import NWBHDF5IO, NWBFile, TimeSeries

from imindbench.pipeline.keles_byd_2024 import pipeline as m


@pytest.fixture
def cached_nwb(tmp_path):
    import datetime

    path = tmp_path / "sub-CS41_ses-P41CSR1_behavior+ecephys.nwb"
    nwb = NWBFile(
        session_description="Local source routing fixture",
        identifier="cached-source",
        session_start_time=datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc),
    )
    nwb.add_acquisition(
        TimeSeries(name="signal", data=np.arange(10), unit="volts", rate=10.0)
    )
    with NWBHDF5IO(str(path), "w") as handle:
        handle.write(nwb)
    return path


def _forbid_network(*args, **kwargs):
    pytest.fail("Local input entered DANDI discovery/download")


def test_local_nwb_manifest_and_download_bypass_dandi(
    tmp_path, cached_nwb, monkeypatch
):
    monkeypatch.setattr(m, "get_nwb_asset_list", _forbid_network)
    monkeypatch.setattr(m, "download_file", _forbid_network)
    args = m.parser.parse_args(["--local-nwb", str(cached_nwb)])
    manifest = m.Pipeline.get_manifest(tmp_path / "raw", args)
    assert list(manifest.index) == ["sub-CS41_ses-P41CSR1"]
    assert manifest.iloc[0].to_dict() == {
        "path": str(cached_nwb),
        "url": None,
        "subject_id": "sub-CS41",
        "stem": cached_nwb.stem,
    }
    pipeline = m.Pipeline(tmp_path / "raw", tmp_path / "processed", args)
    source = pipeline.download(next(manifest.itertuples()))
    assert source == cached_nwb
    with NWBHDF5IO(str(source), "r") as handle:
        np.testing.assert_array_equal(
            handle.read().acquisition["signal"].data[:], np.arange(10)
        )


def test_multiple_local_sources_preserve_given_order(tmp_path, cached_nwb):
    second = tmp_path / "sub-CS42_ses-P42CSR2.nwb"
    second.write_bytes(cached_nwb.read_bytes())
    args = m.parser.parse_args(
        ["--local-nwb", str(second), "--local-nwb", str(cached_nwb)]
    )
    manifest = m.Pipeline.get_manifest(tmp_path / "raw", args)
    assert list(manifest.index) == ["sub-CS42_ses-P42CSR2", "sub-CS41_ses-P41CSR1"]


@pytest.mark.parametrize("flag", ["--redownload", "--hrefs-file"])
def test_local_sources_reject_remote_flags(tmp_path, cached_nwb, flag, monkeypatch):
    monkeypatch.setattr(m, "get_nwb_asset_list", _forbid_network)
    extra = [flag, "remote.txt"] if flag == "--hrefs-file" else [flag]
    args = m.parser.parse_args(["--local-nwb", str(cached_nwb), *extra])
    with pytest.raises(ValueError, match="conflicts"):
        m.Pipeline.get_manifest(tmp_path / "raw", args)


@pytest.mark.parametrize(
    "kind", ["relative", "missing", "directory", "suffix", "identity"]
)
def test_invalid_local_paths_fail_at_manifest_boundary(tmp_path, kind):
    path = tmp_path / "sub-CS41_ses-P41CSR1.nwb"
    if kind == "relative":
        path = Path(path.name)
    elif kind == "directory":
        path.mkdir()
    elif kind == "suffix":
        path = path.with_suffix(".h5")
        path.touch()
    elif kind == "identity":
        path = tmp_path / "sub-CS41_ses-P42CSR1.nwb"
        path.touch()
    args = m.parser.parse_args(["--local-nwb", str(path)])
    with pytest.raises((ValueError, FileNotFoundError)):
        m.Pipeline.get_manifest(tmp_path / "raw", args)


@pytest.mark.parametrize("same_path", [True, False])
def test_duplicate_local_recording_ids_fail(tmp_path, cached_nwb, same_path):
    other = cached_nwb
    if not same_path:
        other = tmp_path / "sub-CS41_ses-P41CSR1.nwb"
        other.write_bytes(cached_nwb.read_bytes())
    args = m.parser.parse_args(
        ["--local-nwb", str(cached_nwb), "--local-nwb", str(other)]
    )
    with pytest.raises(ValueError, match="Duplicate local recording ID"):
        m.Pipeline.get_manifest(tmp_path / "raw", args)


def test_remote_discovery_and_download_route_is_preserved(tmp_path, monkeypatch):
    asset = SimpleNamespace(
        path="sub-CS41/sub-CS41_ses-P41CSR1_behavior+ecephys.nwb",
        download_url="https://example.org/asset",
    )
    calls = []
    monkeypatch.setattr(m, "get_nwb_asset_list", lambda source: [asset])

    def download(path, url, root, overwrite):
        calls.append((path, url, root, overwrite))
        return root / path

    monkeypatch.setattr(m, "download_file", download)
    args = m.parser.parse_args([])
    raw = tmp_path / "raw"
    manifest = m.Pipeline.get_manifest(raw, args)
    assert list(manifest.index) == ["sub-CS41_ses-P41CSR1"]
    source = m.Pipeline(raw, tmp_path / "processed", args).download(
        next(manifest.itertuples())
    )
    assert source == raw / asset.path
    assert calls == [(asset.path, asset.download_url, raw, False)]
