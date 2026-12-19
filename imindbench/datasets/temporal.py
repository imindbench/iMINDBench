# Adapted from neuro-galaxy/torch_brain at 559c81b68bd65ca9d89fbc54ea11887280e1e876.
# SPDX-License-Identifier: Apache-2.0

"""Immutable native selection metadata layered over generic dataset readers."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import h5py

from imindbench.pipeline.temporal_split import (
    MOVIE_DERIVED_VERSION,
    validate_temporal_blocks,
    validate_temporal_windows,
)


def _identity_digest(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def recording_fingerprint(path: Path) -> dict:
    """Capture the file revision used by immutable recording metadata snapshots."""
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


class TemporalBlockDatasetMixin:
    """Read saved temporal blocks and selection identity without loading waveforms.

    Hosts provide ``_dataset_dir``, ``_use_split_selection``, ``recording_ids``,
    and ``get_split_key()``. Place this mixin before the Dataset base.
    Metadata is cached per instance and recordings must remain immutable.
    """

    def __init__(self, *args, **kwargs):
        self._temporal_selection_cache: dict = {}
        self.recording_filter: str | None = None
        super().__init__(*args, **kwargs)

    @staticmethod
    def read_temporal_selection(
        path: Path, split_key: str, *, cache: dict | None = None
    ) -> dict | None:
        """Read block bounds and selection identity without loading waveforms.

        Historical files return None. Cached entries reject changed file revisions;
        signal values and legacy signal hashes do not enter the selection digest.
        """
        key = (path, split_key)
        if cache is not None and key in cache:
            captured, info = cache[key]
            try:
                current = recording_fingerprint(path)
            except FileNotFoundError as exc:
                raise RuntimeError(
                    f"Recording changed after capturing temporal metadata: {path}"
                ) from exc
            if current != captured:
                raise RuntimeError(
                    f"Recording changed after capturing temporal metadata: {path}"
                )
            return deepcopy(info)

        before = recording_fingerprint(path)
        info = None
        with h5py.File(path, "r") as handle:
            if "temporal_splits_json" in handle.attrs:
                brainset = handle.get("brainset")
                if (
                    not isinstance(brainset, h5py.Group)
                    or "derived_version" not in brainset.attrs
                ):
                    raise ValueError(
                        f"Missing brainset.derived_version in {path}. Reprepare the recording."
                    )
                derived_version = brainset.attrs["derived_version"]
                if derived_version != MOVIE_DERIVED_VERSION:
                    raise ValueError(
                        f"Incompatible prepared data in {path}: expected derived_version={MOVIE_DERIVED_VERSION}. "
                        "Reprepare the recording."
                    )
                metadata = json.loads(handle.attrs["temporal_splits_json"])
                if not isinstance(metadata, dict) or any(
                    key in metadata
                    for key in ("protocol", "temporal_protocol", "derived_version")
                ):
                    raise ValueError(
                        "Temporal settings must not duplicate release identity. Reprepare the recording."
                    )
                validate_temporal_blocks(
                    metadata["blocks"],
                    [float(handle["domain"][key][0]) for key in ("start", "end")],
                    context_width_s=metadata["context_width_s"],
                    gap_s=metadata["gap_s"],
                    sampling_rate=float(handle["seeg_data"].attrs["sampling_rate"])
                    if handle["brainset"].attrs.get("id") == "neuroprobe_2025"
                    else None,
                )
                _, _, regime, _, fold, split = split_key.split("$")
                if regime == "within_session":
                    bounds = metadata["blocks"][fold.removeprefix("fold")][split]
                    group = handle["splits"][split_key]
                    starts, ends, labels = (
                        group[field][:] for field in ("start", "end", "label")
                    )
                    try:
                        validate_temporal_windows(
                            starts,
                            ends,
                            labels,
                            bounds=bounds,
                            context_width_s=metadata["context_width_s"],
                        )
                    except ValueError as exc:
                        raise ValueError(f"{exc}: {path}, {split_key}") from exc
                    selection = {
                        "derived_version": derived_version,
                        "metadata": metadata,
                        "split_key": split_key,
                        "start": starts.tolist(),
                        "end": ends.tolist(),
                        "label": labels.tolist(),
                        "channels": handle["channel_splits"][split_key][:].tolist(),
                    }
                    info = {
                        "derived_version": derived_version,
                        "bounds": bounds,
                        "selection_digest": _identity_digest(selection),
                        "recording_path": str(path),
                        "recording_fingerprint": before,
                        "context_width_s": metadata["context_width_s"],
                        "gap_s": metadata["gap_s"],
                    }
        if recording_fingerprint(path) != before:
            raise RuntimeError(
                f"Recording changed while reading temporal metadata: {path}"
            )
        if cache is not None:
            # Readers return fresh mappings so caller mutations cannot alter the snapshot.
            cache[key] = (before.copy(), deepcopy(info))
        return info

    def get_temporal_block(self, recording_id: str) -> dict:
        """Return the prepared split's block for downstream split-local filtering."""
        if not self._use_split_selection or recording_id not in self.recording_ids:
            raise ValueError(
                "Temporal blocks require an active split-selected recording"
            )
        info = self.read_temporal_selection(
            self._dataset_dir / f"{recording_id}.h5",
            self.get_split_key(),
            cache=self._temporal_selection_cache,
        )
        if info is None:
            raise ValueError(
                "Native temporal splits are missing; reprepare this recording"
            )
        return info

    def describe_temporal_selection(self) -> dict:
        """Describe active native selections without loading waveform arrays.

        Explicit-recording and historical-only selections have no temporal
        summary. Mixing historical and native selected recordings is rejected.
        """
        if not self._use_split_selection:
            return {}
        split_key = self.get_split_key()
        selections = {
            rid: self.read_temporal_selection(
                self._dataset_dir / f"{rid}.h5",
                split_key,
                cache=self._temporal_selection_cache,
            )
            for rid in self.recording_ids
        }
        native = {rid: info for rid, info in selections.items() if info is not None}
        if not native:
            return {}
        if len(native) != len(selections):
            raise ValueError("Cannot mix historical and native temporal recordings")
        summary = {
            "derived_version": next(iter(native.values()))["derived_version"],
            "temporal_selection_digests": {
                rid: info["selection_digest"] for rid, info in native.items()
            },
            "temporal_recording_fingerprints": {
                rid: info["recording_fingerprint"] for rid, info in native.items()
            },
        }
        if self.recording_filter is not None:
            summary["recording_ids"] = list(self.recording_ids)
            summary["recording_filter"] = {
                "name": self.recording_filter,
                "recording_ids": list(self.recording_ids),
            }
        return summary
