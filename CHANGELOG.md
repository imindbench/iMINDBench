# Changelog

Notable changes and upgrade actions are recorded here.

## [Unreleased]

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
