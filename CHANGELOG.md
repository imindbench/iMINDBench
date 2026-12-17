# Changelog

Notable changes and upgrade actions are recorded here.

## [Unreleased]

### Added

- Sample-efficiency workflows across all supported models and datasets, with
  training-only fractions and fixed validation/test selections.
- Native temporal pooled training with explicit model capability checks,
  fold-specific Main donors, source-local block filtering, per-source metadata,
  and target-only validation/test.
- Temporal evaluation for processed 1.3.0 recordings with binary 30/70 temporal
  splits and independent filtering of each split block.
- Release-scoped `decodable` (Main) and `default` (All) presets, with packaged Main membership and
  supported-fold manifests shared across models, packaged under
  `processed_1.3.0`.
- Block-filter preprocessing recipes for Multi-STFT, 500 Hz waveforms, DIVER,
  and BaRISTA across Neuroprobe, BYD, and PIPPI. PIPPI uses 50 Hz notch harmonics.
- Run provenance recording source revisions/checksums, tracked code edits,
  checkpoint checksums, and the saved Hydra configuration.

### Changed

- Main pooled training resolves task/fold donor membership before recording
  release checks and lazy H5 initialization. Unused tier recordings and unused
  source target anchors are not required. Missing or incompatible selected donors
  still fail fast, and empty Main sources retain their skip behavior. Target
  validation/test splits and within-session selection are unchanged.
- Removed raw context, target cropping and the legacy DIVER filter along with
  their eight waveform presets. Raw context could cross temporal split boundaries.
  Use the dataset-specific block recipes in the README.
- Grid targets and training donors share cohort JSON loading and validation,
  including custom directories. Temporal cohorts require explicit `1.3.0`;
  legacy unversioned manifests remain exclusive to the original evaluator.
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
  Matching data and cohort `derived_version` are required; original 1.1.2 workflows
  remain in iMINDBench 0.1.1.
- Prepared data 1.3.0 is the sole release identity for the 30/70 data and its
  selection contract. Reprepare older recordings for this release.
  Main membership, scoring, model settings and package version 0.2.0 are unchanged.
- Setup and evaluation examples now target processed 1.3.0. Prepare this release
  in a separate directory and select the corresponding block-filter recipe.
  Use iMINDBench 0.1.1 and its dependency specification for the original 1.1.2 benchmark.
- iMINDBench pins generic TorchBrain and its packaged preparation pipeline pins
  Neuroprobe to reviewed commits. Preserve those source identities when
  reproducing evaluations.

## [0.1.1] - Release pending

### Changed

- Restored automatic BYD downloads from DANDI. The isolated preparation pipeline
  uses DANDI 0.85.0, PyNWB 3.1.0 and HDMF 4.1.0. Cached NWB files still work.
- Grid targets and training donors share cohort JSON loading and validation.
  Original manifests may omit `derived_version` or declare `1.1.2`; incompatible
  declarations are rejected even in custom directories. Recording metadata
  still requires the saved prepared-data version.
- Release candidate 0.1.1 uses processed 1.1.2 and the original benchmark protocol,
  including the existing decodable manifests, transfer, and multi-dataset workflows.
  The cohort folder is named `processed_1.1.2`; membership is unchanged.
- Example paths use caller-chosen directory names; compatibility is checked from
  saved prepared-data metadata.
- Installation and CI use pyproject.toml with immutable generic TorchBrain
  commit `79c409534ad473f2c61f889e65d6c6f4ad012c9f` and pinned evaluation
  dependencies. Benchmark preparation pipelines and assets belong to iMINDBench.
  Neuroprobe preparation uses 0.1.7 in its isolated environment.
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
