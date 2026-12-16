# Changelog

Notable changes and upgrade actions are recorded here.

## [Unreleased]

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
