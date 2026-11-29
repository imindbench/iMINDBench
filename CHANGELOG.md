# Changelog

Notable changes and upgrade actions are recorded here.

## [Unreleased]

### Added

- Sample-efficiency workflows across all supported models and datasets, with
  training-only fractions and fixed validation/test selections.
- Native temporal pooled training with explicit model capability checks,
  fold-specific Main donors, source-local block filtering, per-source metadata,
  and target-only validation/test.
- Temporal evaluation for processed 1.2.0 recordings using `shared-temporal-v1`
  binary temporal splits and independent filtering of each split block.
- Release-scoped `decodable` (Main) and `default` (All) presets, with packaged Main membership and
  supported-fold manifests shared across models, packaged under
  `stft_or_htnet_500hz_val_mean0p60_v0.2.0`.
- Block-filter preprocessing recipes for Multi-STFT, 500 Hz waveforms, DIVER,
  and BaRISTA across Neuroprobe, BYD, and PIPPI. PIPPI uses 50 Hz notch harmonics.
- Run provenance recording source revisions/checksums, tracked code edits,
  checkpoint checksums, and the saved Hydra configuration.

### Changed

- Shared-filter presets explicitly record notch frequencies, high-pass cutoffs,
  and phase settings in exported preprocessing configs, preserving their existing
  numerical defaults. High-pass cutoffs reject invalid types, non-finite/negative
  values, and values at or above Nyquist; use `0.0` to disable high-pass filtering.
- Train-source and preprocessed-split caches made before configurable notch
  filtering are invalidated, including entries whose config already contained
  a previously ignored `notch_freqs` field. Rebuild these caches with `read_write`
  or `refresh` before using `read_only`. Existing filtered-block arrays remain
  reusable when their filter identity is unchanged. Use a new output root when
  effective settings change: completed result JSONs are still skipped by filename.
- Standard experiment names now select this release's temporal cohort policy.
  Native data and cohort protocol metadata are required; original 1.1.x workflows
  remain in iMINDBench 0.1.1.
- Setup and evaluation examples now target processed 1.2.0. Prepare this release
  in a separate directory and select the corresponding block-filter recipe.
  Use iMINDBench 0.1.1 and its dependency specification for the original 1.1.2 benchmark.
- TorchBrain temporarily follows its temporal development branch until the PR
  merges; pin the reviewed commit before publishing. Its pipeline selects the
  isolated Neuroprobe preparation dependency.

## [0.1.1] - Release pending

### Changed

- Release candidate 0.1.1 uses processed 1.1.2 and the original benchmark protocol,
  including the existing decodable manifests, transfer, and multi-dataset workflows.
  The cohort folder is named `stft_or_htnet_500hz_val_mean0p60_v0.1.1`; membership is unchanged.
- Installation and CI use pyproject.toml with the TorchBrain development branch
  and pinned evaluation dependencies. Pin the reviewed TorchBrain commit before
  publishing the release. The preparation pipeline uses
  Neuroprobe 0.1.7 in its isolated environment.
- TorchBrain's chronological annotation exports distinguish newly prepared 1.1.2
  data from 1.1.0/1.1.1. Selection membership is preserved, but saved ordering,
  cache identities, and neural minibatches can differ. Existing files are not rewritten.

### Fixed

- DIVER: attention dropout no longer runs in eval mode. `GroupedQueryAttention`
  passed `dropout_p` to `scaled_dot_product_attention` unconditionally, so
  frozen-backbone features changed on every forward pass. DIVER evaluation
  results may shift slightly.

## [0.1.0] - 2026-09-20

### Added

- Initial versioned release of the public iMINDBench evaluation package.
- Evaluation workflows for NeuroprobeV2, Bang! You're Dead, and PIPPI, with
  bundled preprocessing configs, baseline and pretrained-model integrations,
  and result JSON export.
- Dataset launch scripts for within-session evaluation and supported transfer
  and sample-efficiency experiments.

### Release notes

- Establishes the existing `main` implementation as the versioned baseline;
  no preprocessing, training, or evaluation behavior changes in this release.
- CPU evaluation supports Python 3.10–3.13; GPU models on newer Python versions
  are not yet validated. See the README for dependencies and checkpoint setup.
