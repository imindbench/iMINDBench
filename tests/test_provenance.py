"""Local model changes and the actual checkpoint are traceable from the run."""

import hashlib
import json
import subprocess
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from imindbench.utils import provenance


def test_records_imported_git_source_and_used_checkpoint(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    package = repo / "imindbench"
    package.mkdir(parents=True)
    module = package / "__init__.py"
    module.write_text("value = 1\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "Initial model",
        ],
        check=True,
    )
    monkeypatch.setattr(
        provenance.importlib.util,
        "find_spec",
        lambda name: (
            SimpleNamespace(origin=str(module)) if name == "imindbench" else None
        ),
    )
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"test weights")
    cfg = OmegaConf.create(
        dict(
            model=dict(upstream_ckpt=str(checkpoint)),
            preprocessor=dict(name="standardize"),
        )
    )
    run = tmp_path / "run"
    provenance.write_run_provenance(cfg, run)
    clean = json.loads((run / "provenance.json").read_text())
    assert clean["sources"]["imindbench"]["git_status"] == []
    assert clean["sources"]["imindbench"]["git_commit"]
    assert (
        clean["checkpoints"][str(checkpoint)]
        == hashlib.sha256(b"test weights").hexdigest()
    )
    module.write_text("value = 2\n")
    (package / "custom_model.py").write_text("custom = True\n")
    provenance.write_run_provenance(cfg, run)
    dirty = json.loads((run / "provenance.json").read_text())["sources"]["imindbench"]
    assert (
        dirty["python_source_sha256"]
        != clean["sources"]["imindbench"]["python_source_sha256"]
    )
    assert any("custom_model.py" in row for row in dirty["git_status"])
    assert "+value = 2" in (run / dirty["tracked_changes_patch"]).read_text()
    installed = repo / "site-packages/imindbench"
    installed.mkdir(parents=True)
    imported = installed / "__init__.py"
    imported.write_text("value = 3\n")
    monkeypatch.setattr(
        provenance.importlib.util,
        "find_spec",
        lambda name: (
            SimpleNamespace(origin=str(imported)) if name == "imindbench" else None
        ),
    )
    provenance.write_run_provenance(cfg, run)
    wheel_source = json.loads((run / "provenance.json").read_text())["sources"][
        "imindbench"
    ]
    assert wheel_source["git_commit"] is None
    assert wheel_source["git_status"] is None


@pytest.mark.parametrize("matches_install", [True, False])
def test_records_pip_vcs_commit_only_for_owned_source(
    tmp_path, monkeypatch, matches_install
):
    site = tmp_path / "site-packages"
    package = site / "torch_brain"
    package.mkdir(parents=True)
    module = package / "__init__.py"
    module.write_text("value = 1\n")
    metadata = site / "torch_brain-0.0.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: torch_brain\nVersion: 0.0.0\n"
    )
    (metadata / "RECORD").write_text("torch_brain/__init__.py,,\n")
    (metadata / "direct_url.json").write_text(
        json.dumps(
            {
                "url": "https://example.com/torch_brain.git",
                "vcs_info": {
                    "vcs": "git",
                    "requested_revision": "gc/shared-temporal-splits",
                    "commit_id": "a" * 40,
                },
            }
        )
    )
    monkeypatch.syspath_prepend(str(site))
    if not matches_install:
        module = tmp_path / "local-model" / "torch_brain" / "__init__.py"
        module.parent.mkdir(parents=True)
        module.write_text("value = 2\n")
    monkeypatch.setattr(
        provenance.importlib.util,
        "find_spec",
        lambda name: (
            SimpleNamespace(origin=str(module)) if name == "torch_brain" else None
        ),
    )
    cfg = OmegaConf.create(dict(model={}, preprocessor=dict(name="standardize")))
    run = tmp_path / "run"
    provenance.write_run_provenance(cfg, run)
    source = json.loads((run / "provenance.json").read_text())["sources"]["torch_brain"]
    assert source["git_commit"] == ("a" * 40 if matches_install else None)
    assert source["git_status"] is None


def test_missing_selected_checkpoint_fails_before_evaluation(tmp_path):
    cfg = OmegaConf.create(
        dict(
            model=dict(upstream_ckpt=str(tmp_path / "missing.pt")),
            preprocessor=dict(name="standardize"),
        )
    )
    with pytest.raises(FileNotFoundError):
        provenance.write_run_provenance(cfg, tmp_path / "run")


def test_random_initialization_does_not_read_unused_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance.importlib.util, "find_spec", lambda name: None)
    cfg = OmegaConf.create(
        dict(
            model=dict(upstream_ckpt=str(tmp_path / "unused.pt"), random_init=True),
            preprocessor=dict(name="standardize"),
        )
    )
    run = tmp_path / "run"
    provenance.write_run_provenance(cfg, run)
    assert json.loads((run / "provenance.json").read_text())["checkpoints"] == {}
