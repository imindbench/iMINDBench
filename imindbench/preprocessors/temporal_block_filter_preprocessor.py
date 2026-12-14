"""Declaration of block-local filtering; execution belongs to the dataset reader."""

from numbers import Real

import numpy as np
import scipy

from . import CompositePreprocessor, register_preprocessor
from .time_domain_filter_preprocessor import TimeDomainFilterPreprocessor

BLOCK_CACHE_VERSION = "1"


def temporal_block_cache_identity(preprocessor):
    stages = (
        preprocessor.preprocessors
        if isinstance(preprocessor, CompositePreprocessor)
        else [preprocessor]
    )
    if any(isinstance(stage, TemporalBlockFilterPreprocessor) for stage in stages):
        return {
            "version": BLOCK_CACHE_VERSION,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        }
    return None


@register_preprocessor("temporal_block_filter")
class TemporalBlockFilterPreprocessor(TimeDomainFilterPreprocessor):
    def __init__(self, cfg):
        rate = cfg.get("sampling_rate")
        if (
            isinstance(rate, bool)
            or not isinstance(rate, Real)
            or not np.isfinite(rate)
            or rate <= 0
        ):
            raise ValueError(
                "temporal_block_filter requires an explicit positive sampling_rate"
            )
        if cfg.get("session_wise", False) or cfg.get("filter_cache_enabled", False):
            raise ValueError(
                "Block filtering cannot use session_wise or per-window filter caches"
            )
        self.cache_dir = cfg.get("cache_dir")
        if not isinstance(self.cache_dir, str) or not self.cache_dir.strip():
            raise ValueError(
                "temporal_block_filter.cache_dir must be a nonempty string"
            )
        self.cache_mode = cfg.get("cache_mode", "cached")
        if self.cache_mode not in {"cached", "read-only"}:
            raise ValueError(
                "Block cache_mode must be cached or read-only; use a new cache directory to rebuild"
            )
        self.channel_batch_size = cfg.get("channel_batch_size", 8)
        if type(self.channel_batch_size) is not int or self.channel_batch_size < 1:
            raise ValueError("channel_batch_size must be a positive integer")
        super().__init__(cfg)

    def transform_samples(self, samples):
        raise RuntimeError(
            "temporal_block_filter must run through the temporal dataset reader"
        )
