# Adapted from neuro-galaxy/torch_brain at 3baf5606057463f0653d7c137b5fb150c5bafa8b.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import h5py
from torch_brain.pipeline.config import CONFIG_FILE, load_config

from imindbench.pipeline.temporal_split import (
    MOVIE_DERIVED_VERSION as PREPARED_DATA_VERSION,
)


def validate_prepared_recordings(dataset_dir: Path, recording_ids: list[str]) -> None:
    """Check every selected recording's release before initializing lazy data."""
    for recording_id in recording_ids:
        path = dataset_dir / f"{recording_id}.h5"
        with h5py.File(path, "r") as handle:
            brainset = handle.get("brainset")
            if (
                not isinstance(brainset, h5py.Group)
                or "derived_version" not in brainset.attrs
            ):
                raise ValueError(
                    f"{path}: missing brainset.derived_version; "
                    f"this release requires prepared {PREPARED_DATA_VERSION} data. "
                    "Use matching prepared data or reprepare the recording."
                )
            version = brainset.attrs["derived_version"]
            if not isinstance(version, str) or version != PREPARED_DATA_VERSION:
                raise ValueError(
                    f"{path}: expected brainset.derived_version="
                    f"{PREPARED_DATA_VERSION!r}, found {version!r} "
                    f"({type(version).__name__}). Use matching prepared data "
                    "and evaluator releases."
                )


def get_processed_dir(path: Path = CONFIG_FILE) -> str:
    """Return ``processed_dir`` from config, or raise if unavailable."""
    config = load_config(path)
    if config is None:
        raise FileNotFoundError(
            f"Config not found at {path}. "
            "Please run `brainsets config set` or pass `root` explicitly."
        )
    return config["processed_dir"]
