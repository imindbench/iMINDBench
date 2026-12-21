"""One Exca memory-mapped array per signal/block/channels/filter identity.

Filtering batches channels, never time: causal state and zero-phase padding stay
inside one split's continuous block. Tasks, labels and balancing do not enter keys.
"""

import fcntl
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import exca
import h5py
import numpy as np
import scipy
from pydantic import BaseModel
from torch_brain.data import IrregularTimeSeries

from imindbench.datasets.temporal import recording_fingerprint
from imindbench.preprocessors.temporal_block_filter_preprocessor import (
    BLOCK_CACHE_VERSION,
)
from imindbench.preprocessors.time_domain_filter_preprocessor import (
    TimeDomainFilterPreprocessor,
)
from imindbench.utils.window_slicing import recording_window_indices


def block_uid(item):
    return hashlib.sha256(
        json.dumps(item["identity"], sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _signal_identity(handle):
    """Hash raw signal/timing content; task selections do not enter block identity."""
    digest = hashlib.sha256()
    group = handle["seeg_data"]
    for key, value in sorted(group.attrs.items()):
        digest.update(f"{key}:{value}".encode())
    names = ["data", "domain/start", "domain/end"]
    if "timestamps" in group:
        names.append("timestamps")
    for name in names:
        array = group[name]
        digest.update(f"{name}:{array.shape}:{array.dtype}".encode())
        row_bytes = max(1, int(np.prod(array.shape[1:])) * array.dtype.itemsize)
        chunk = max(1, 16 * 1024**2 // row_bytes)
        for start in range(0, len(array), chunk):
            digest.update(np.ascontiguousarray(array[start : start + chunk]).tobytes())
    return digest.hexdigest()


def _recording_signal_identity(path, fingerprint, cache_dir, *, read_only):
    """Scan once per file revision, sharing the small receipt across tasks/workers.

    Prepared files remain immutable during a run. The path/stat key detects
    ordinary edits or replacement; only signal content enters the block key.
    Stored H5 hash attributes are not used to establish signal identity.
    """
    key = hashlib.sha256(
        json.dumps(
            {"path": str(path.resolve()), "fingerprint": fingerprint},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    receipt = cache_dir / "signal_identities" / f"{key}.sha256"
    with (cache_dir / "locks" / f"signal-{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if recording_fingerprint(path) != fingerprint:
            raise ValueError("Recording changed after reading native temporal metadata")
        if receipt.exists():
            identity = receipt.read_text().strip()
            if len(identity) != 64 or any(
                c not in "0123456789abcdef" for c in identity
            ):
                raise ValueError(f"Invalid signal identity receipt: {receipt}")
        else:
            with h5py.File(path, "r") as handle:
                identity = _signal_identity(handle)
            if recording_fingerprint(path) != fingerprint:
                raise ValueError("Recording changed while hashing signal content")
            if not read_only:
                receipt.parent.mkdir(exist_ok=True)
                with TemporaryDirectory(prefix="signal-stage-", dir=cache_dir) as temp:
                    staged = Path(temp) / "identity.sha256"
                    staged.write_text(identity + "\n")
                    staged.replace(receipt)
        if recording_fingerprint(path) != fingerprint:
            raise ValueError("Recording changed while reading signal identity")
    return identity


class FilteredBlockTask(BaseModel):
    """Exca owns array publication and indexing; each item carries its full identity."""

    infra: exca.MapInfra = exca.MapInfra(
        version=BLOCK_CACHE_VERSION, keep_in_ram=False, cluster=None
    )

    @infra.apply(item_uid=block_uid, cache_type="NumpyMemmapArray")
    def process(self, items: list[dict]) -> Iterator[np.ndarray]:
        for item in items:
            identity = item["identity"]
            path = Path(item["recording_path"])
            if recording_fingerprint(path) != item["recording_fingerprint"]:
                raise ValueError(
                    "Recording changed after reading native temporal metadata"
                )
            first, last = identity["rows"]
            channels = identity["channels"]
            filt = TimeDomainFilterPreprocessor(identity["filter"])
            # Staging limits RAM to a few channels; Exca atomically publishes the
            # completed .npy and reopens it read-only. No window arrays are stored.
            with TemporaryDirectory(
                prefix="block-stage-", dir=item["cache_dir"]
            ) as temp:
                staged = Path(temp) / "block.npy"
                # Sequential writes avoid mmap dirty-page throttling on shared
                # filesystems. Channel batches are contiguous rows in this NPY.
                with staged.open("wb") as stream, h5py.File(path, "r") as handle:
                    np.lib.format.write_array_header_1_0(
                        stream,
                        dict(
                            descr=np.dtype(np.float32).str,
                            fortran_order=False,
                            shape=(len(channels), last - first),
                        ),
                    )
                    source = handle["seeg_data/data"]
                    batch = item["channel_batch_size"]
                    for lo in range(0, len(channels), batch):
                        selected = channels[lo : lo + batch]
                        # h5py requires sorted indices; restore the requested order.
                        order = np.argsort(selected)
                        values = np.asarray(
                            source[first:last, np.asarray(selected)[order]],
                            dtype=np.float32,
                        ).T
                        filtered = filt.filter_array(values[np.argsort(order)])
                        np.asarray(filtered, dtype=np.float32, order="C").tofile(stream)
                if recording_fingerprint(path) != item["recording_fingerprint"]:
                    raise ValueError("Recording changed during block filtering")
                out = np.load(staged, mmap_mode="r")
                yield out
                del out


class TemporalBlockReader:
    def __init__(self, provider, preprocessor, policy):
        if policy != "ceil":
            raise ValueError("Temporal blocks require ceil slicing")
        self.provider = provider
        self.preprocessor = preprocessor
        self.cache_dir = Path(preprocessor.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "locks").mkdir(exist_ok=True)
        self.blocks = {}

    def read(self, recording_id, recording, channels, start, end):
        if recording_id not in self.blocks:
            info = self.provider.get_temporal_block(recording_id)
            if (
                recording_fingerprint(Path(info["recording_path"]))
                != info["recording_fingerprint"]
            ):
                raise ValueError(
                    "Recording changed after reading native temporal metadata"
                )
            lo, hi = info["bounds"]
            first, last = recording_window_indices(recording, lo, hi)
            series = recording.seeg_data
            rate = (
                self.provider.get_sampling_rate(recording_id)
                if hasattr(self.provider, "get_sampling_rate")
                else self.provider.sampling_rate
            )
            if rate != self.preprocessor.filter_identity["sampling_rate"]:
                raise ValueError(
                    f"Filter sampling_rate does not match recording rate {rate}"
                )
            # Regular grids are implicit; only stored timestamps need a continuity scan.
            if isinstance(series, IrregularTimeSeries):
                stamps = series.timestamps
                for pos in range(first, last - 1, 100000):
                    diffs = np.diff(stamps[pos : min(pos + 100001, last)])
                    if not np.allclose(diffs, 1 / rate, rtol=1e-5, atol=1e-8):
                        raise ValueError(
                            "Temporal block filtering requires a contiguous sampling grid"
                        )
            channels = np.asarray(channels).tolist()
            if not channels or len(set(channels)) != len(channels) or last <= first:
                raise ValueError(
                    "Block must contain samples and unique selected channels"
                )
            identity = dict(
                signal_identity=_recording_signal_identity(
                    Path(info["recording_path"]),
                    info["recording_fingerprint"],
                    self.cache_dir,
                    read_only=self.preprocessor.cache_mode == "read-only",
                ),
                bounds=info["bounds"],
                rows=[first, last],
                channels=channels,
                filter=self.preprocessor.filter_identity,
                input_dtype="float32",
                scipy_version=scipy.__version__,
                numpy_version=np.__version__,
            )
            item = dict(
                identity=identity,
                recording_path=info["recording_path"],
                recording_fingerprint=info["recording_fingerprint"],
                cache_dir=str(self.cache_dir),
                channel_batch_size=self.preprocessor.channel_batch_size,
            )
            # Exca 0.5 local execution has no per-item worker lock. Serialize same
            # misses across processes, then recheck the shared index inside lock.
            with (self.cache_dir / "locks" / f"{block_uid(item)}.lock").open(
                "a"
            ) as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                task = FilteredBlockTask(
                    infra=dict(
                        folder=str(self.cache_dir / "arrays"),
                        mode=self.preprocessor.cache_mode,
                        keep_in_ram=False,
                    )
                )
                array = next(task.process([item]))
            if (
                array.shape != (len(channels), last - first)
                or array.dtype != np.float32
            ):
                raise ValueError(
                    "Invalid cached block shape/dtype; rebuild in a new cache directory"
                )
            self.blocks[recording_id] = (array, first, last, lo, hi, channels)
        array, first, last, lo, hi, saved_channels = self.blocks[recording_id]
        if list(channels) != saved_channels:
            raise ValueError("Channel order changed within one temporal block reader")
        i, j = recording_window_indices(recording, start, end)
        if start < lo or end > hi or i < first or j > last or j <= i:
            raise ValueError("Target window crosses its temporal block boundary")
        return np.array(array[:, i - first : j - first], dtype=np.float32, copy=True)
