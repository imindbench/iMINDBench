"""Record imported code and used checkpoint identities beside a run's config."""

import hashlib
import importlib.metadata
import importlib.util
import json
import subprocess
from pathlib import Path

from imindbench.utils.result_io import write_result_json


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(folder, *args):
    try:
        result = subprocess.run(
            ["git", "-C", str(folder), *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def _source_identity(name, run_dir):
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        return None
    origin = Path(spec.origin).resolve()
    folder = origin.parent
    digest = hashlib.sha256()
    # Include new, untracked model modules as well as committed Python code.
    for path in sorted(folder.rglob("*.py")):
        digest.update(str(path.relative_to(folder)).encode() + b"\0")
        digest.update(path.read_bytes())
    try:
        installed = importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        installed = None
    # An installed wheel can sit inside an unrelated repository's output tree.
    # Attribute Git state only when this imported package is actually tracked.
    tracked = _git(folder, "ls-files", "--error-unmatch", "--", origin.name)
    commit = _git(folder, "rev-parse", "HEAD") if tracked else None
    # Pip's VCS installs retain the resolved commit even without a Git checkout.
    # Check ownership so a local module cannot inherit another install's revision.
    if not commit and installed is not None:
        owned = any(
            installed.locate_file(path).resolve() == origin
            for path in installed.files or []
        )
        direct_url = installed.read_text("direct_url.json") if owned else None
        if direct_url:
            vcs = json.loads(direct_url).get("vcs_info", {})
            if vcs.get("vcs") == "git":
                commit = vcs.get("commit_id")
    status = (
        _git(folder, "status", "--porcelain", "--untracked-files=all", "--", ".")
        if tracked
        else None
    )
    changes = _git(folder, "diff", "--binary", "HEAD", "--", ".") if status else None
    patch = None
    if changes:
        patch = f"{name}.patch"
        (run_dir / patch).write_text(changes)
    return dict(
        imported_from=str(origin),
        installed_version=installed.version if installed else None,
        python_source_sha256=digest.hexdigest(),
        git_commit=commit.strip() if commit else None,
        git_status=status.splitlines() if status is not None else None,
        tracked_changes_patch=patch,
    )


def write_run_provenance(cfg, run_dir):
    """Capture source state before fold execution; runtime paths stay in Hydra YAML.

    Git metadata is optional for wheel installs. Hashes identify source changes.
    Commit new model files so their contents can be recovered by revision.
    Only checkpoints used by the selected model/preprocessor are read.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    stages = [cfg.model, *cfg.preprocessor.get("chain", [cfg.preprocessor])]
    checkpoints = {}
    for stage in stages:
        if stage.get("random_init", False):
            continue
        value = stage.get("upstream_ckpt")
        if value is None:
            continue
        path = Path(value).expanduser().resolve()
        if str(path) not in checkpoints:
            checkpoints[str(path)] = _sha256(path)
    config = run_dir / ".hydra/config.yaml"
    write_result_json(
        dict(
            sources={
                name: _source_identity(name, run_dir)
                for name in ("imindbench", "torch_brain", "neuroprobe")
            },
            checkpoints=checkpoints,
            config_file=".hydra/config.yaml" if config.exists() else None,
            config_sha256=_sha256(config) if config.exists() else None,
        ),
        run_dir / "provenance.json",
    )
