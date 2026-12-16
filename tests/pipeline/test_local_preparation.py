from pathlib import Path

import pytest
from click.testing import CliRunner
from torch_brain.pipeline._cli import cli


@pytest.mark.parametrize(
    "dataset", ["neuroprobe_2025", "keles_byd_2024", "berezutskaya_pippi_2022"]
)
def test_prepare_local_pipeline_from_checkout(monkeypatch, tmp_path, dataset):
    from torch_brain.pipeline._cli import cli_prepare

    monkeypatch.setattr(
        cli_prepare, "_determine_torch_brain_spec", lambda: "torch_brain==0.2.2"
    )
    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)
    commands = []
    monkeypatch.setattr(
        cli_prepare.subprocess,
        "run",
        lambda command, **kwargs: commands.append(command),
    )
    result = CliRunner().invoke(
        cli,
        [
            "prepare",
            f"./imindbench/pipeline/{dataset}",
            "--local",
            "--raw-dir",
            str(tmp_path / "raw"),
            "--processed-dir",
            str(tmp_path / "processed"),
            "--single",
            "recording",
            "--full",
        ],
    )
    assert result.exit_code == 0, result.output
    assert len(commands) == 1
    command = commands[0]
    assert command[:2] == ["uv", "run"]
    assert "--isolated" in command
    pipeline = Path(command[command.index("torch_brain.pipeline.runner") + 1])
    assert pipeline.resolve() == root / "imindbench/pipeline" / dataset / "pipeline.py"
    assert "--single=recording" in command
    assert command[-1] == "--full"
    deps = command[command.index("--with") + 1]
    assert "imindbench" not in deps
    if dataset == "keles_byd_2024":
        assert "dandi==0.85.0" in deps
        assert "pynwb==3.1.0" in deps
        assert "hdmf==4.1.0" in deps
        assert "numpy==1.26.4" in deps
        assert "pandas==2.2.2" in deps
        assert "h5py==3.11.0" in deps
