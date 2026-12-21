# iMINDBench

iEEG Multi-Institution Neural Decoding Benchmark codebase. Includes preprocessing, models, and evaluation code. Prepare datasets with the packaged pipelines (see [Prepare data](#2-prepare-data)).

[![Paper](https://img.shields.io/badge/arXiv-2609.18104-red)](http://arxiv.org/abs/2609.18104)
[![Website](https://img.shields.io/badge/Website-blue)](https://imindbench.github.io/)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-orange)](https://imindbench.github.io/leaderboard/)
[![Dataset](https://img.shields.io/badge/Dataset-teal)](imindbench/pipeline/)

[Getting started](#getting-started) | [Prepare data](#2-prepare-data) | [Full benchmark](#evaluate-the-complete-benchmark) | [Pretrained weights](#pretrained-weights) | [Customize](#customize) | [Outputs](#outputs) | [Changelog](CHANGELOG.md) | [Citation](#citation)

## Getting started

### 1. Install

#### Version compatibility

Choose the software version once, when you check out the code. If you already
have prepared recordings, match their processed-data version to the table.
To work in a fork, see [Customize](#customize).

| iMINDBench | Processed data | Protocol |
| --- | --- | --- |
| 0.1.1 | 1.1.2 | Original |
| 0.2.0 | 1.3.0 | Temporal (30/70) |

**Check out the version described here**

```bash
git clone --branch gc/native-temporal-evaluation https://github.com/imindbench/iMINDBench.git
cd iMINDBench
```

For a [published release](https://github.com/imindbench/iMINDBench/tags), replace
the branch name with its tag. To reproduce a result from an existing clean checkout,
run `git fetch --tags` and `git switch --detach <tag-or-commit>` using the recorded revision.

#### Set up the environment

Run the following commands from the repository root.
The same install command uses the selected revision's dependencies, pipelines
and cohort manifests. Keep separate environments and data directories when
working with multiple releases.

```bash
conda create -n imindbench python=3.10 pip
conda activate imindbench
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m pip check
```

The editable install picks up local code changes immediately. CPU evaluation
is tested on Python 3.10–3.13. GPU models on newer Python versions are unverified.

- The base install includes evaluation and development tools. Add model extras
  as needed with `python -m pip install -e '.[dev,diver]'` for DIVER,
  `'.[dev,barista,warmup]'` for BaRISTA, or `'.[dev,models]'` for all models.
  BaRISTA requires compatible CUDA/xformers.
- Requires internet access and Git; GPU models also need a compatible CUDA runtime.
- Obtain pretrained weights separately; see [Pretrained weights](#pretrained-weights).

For reproducible results, install a fixed revision non-editably in a clean
environment. Record the commit, dependencies, data version, cohort, configuration,
seeds and checkpoint hashes. Keep active run environments unchanged.

### 2. Prepare data

Preparation writes **1.3.0 temporal data**. Store each processed version in a
separate directory and select the matching preprocessor under [Full benchmark](#evaluate-the-complete-benchmark).
For the original 1.1.2 benchmark, use the matching iMINDBench 0.1.1 release and
its dependency specification in a separate installation.

TorchBrain is pinned to the immutable generic upstream commit
`79c409534ad473f2c61f889e65d6c6f4ad012c9f`. Benchmark readers, pipelines and
assets are installed with iMINDBench; no TorchBrain benchmark dataset branch is required.

Activate the environment from step 1 and change into the **iMINDBench repository
root** (the directory containing `pyproject.toml` and `imindbench/`). If you are
already there, skip this step.

```bash
cd /path/to/iMINDBench
```

Run the command for your dataset from that directory. Replace the example
paths with absolute paths outside the checkout. If you already have BYD files,
see [BYD cached raw data](#byd-cached-raw-data).

```bash
# Neuroprobe
brainsets prepare ./imindbench/pipeline/neuroprobe_2025 --local \
  --raw-dir /path/to/raw --processed-dir /path/to/processed

# BYD
brainsets prepare ./imindbench/pipeline/keles_byd_2024 --local \
  --raw-dir /path/to/raw --processed-dir /path/to/processed

# PIPPI
brainsets prepare ./imindbench/pipeline/berezutskaya_pippi_2022 --local \
  --raw-dir /path/to/raw --processed-dir /path/to/processed
```

- Brainsets downloads recordings and creates an isolated Python 3.11 environment
  from each pipeline's declared preparation dependencies. The pipeline loads its
  bundled helper and annotation resources from this checkout.
- Keep the checkout fixed during preparation. For reproducible preparation,
  record its commit and any local changes. `--use-active-env` is a development
  option requiring the preparation dependencies.
- Preparation and grid evaluation share the [benchmark targets](imindbench/pipeline/benchmark_targets.py)
  listed by count below. Add `--list` to inspect recording IDs or `--single ID` for one.
  Use `--full` for all available recordings, `--full --list` to inspect them, or
  `--full --single ID` for one outside the benchmark. Explicit BYD file lists
  (`--local-nwb` or `--hrefs-file`) select their own recordings.
  `brainsets prepare --help` lists the generic runner options.
- Allow sufficient storage and follow the dataset's terms.

| Dataset | Pipeline directory under `imindbench/pipeline/` | Evaluation name | Benchmark subject/session pairs |
| --- | --- | --- | ---: |
| NeuroprobeV2 | `neuroprobe_2025` | `neuroprobev2` | 5 |
| Bang! You're Dead | `keles_byd_2024` | `kelesbyd2024` | 29 |
| PIPPI | `berezutskaya_pippi_2022` | `berezutskayapippi2022` | 5 |

Prepare each dataset into the same processed root to run the complete benchmark.
Each pipeline creates its own named subdirectory.

**Transfer data:** Main pooled training selects the task/fold's donor membership
before opening recordings. The default five Neuroprobe benchmark recordings
cover its packaged Main cohort; unused Lite recordings are not required.
Custom cohorts must provide every selected donor in the configured tier. Missing,
ambiguous or incompatible required donors fail immediately rather than silently
shrinking the pool. Non-Main pooled runs still require their full eligible pool.

This release requires saved `brainset.derived_version="1.3.0"` on every selected
recording, including donor recordings and explicit recording lists. Readers check
only metadata before initializing lazy data or accessing waveforms. Missing,
non-string or other release identities fail immediately. Use the matching
evaluator for original 1.1.2 data; renaming a directory does not change its data release.

Cohort JSONs must explicitly declare `derived_version: "1.3.0"`. The same
loader checks grid targets and training donors, including custom manifest
directories. Missing, malformed or incompatible versions are rejected. Use the
original evaluator for legacy unversioned or explicit 1.1.2 cohort manifests.

The pinned Neuroprobe library generates within-session folds and applies the
tier budgets. iMINDBench validates the boundaries and saves the windows and
channel masks. Evaluation reads the saved splits without importing Neuroprobe.

PIPPI pins NumPy, pandas, SciPy and h5py to reproduce CSV timestamps and
recording selections for processed 1.3.0.

All three preparation pipelines default to `--balance-seed 42`, matching the
benchmark recordings. To reuse BYD or PIPPI files prepared with the previous
default, pass `--balance-seed 0`. To regenerate them with seed 42, use a fresh
processed directory or `--reprocess`.

Prepared data `derived_version=1.3.0` identifies the 30/70 recording-time cuts.
Reprepare older recordings in a separate directory. Use the packaged 1.3.0
Main manifests and fresh feature cache directories.

#### BYD cached raw data

The BYD command above downloads recordings from [DANDI](https://dandiarchive.org/dandiset/000623).
To reuse existing NWB files without contacting the archive, pass absolute paths
from the same repository root.

```bash
brainsets prepare ./imindbench/pipeline/keles_byd_2024 --local \
  --raw-dir /path/to/raw --processed-dir /path/to/processed \
  --local-nwb /path/to/raw/sub-CS41_ses-P41CSR1_behavior+ecephys.nwb \
  --single sub-CS41_ses-P41CSR1
```

For multiple files, omit `--single` and repeat `--local-nwb` for each path.
The pipeline preserves the supplied order. Use canonical filenames with unique
recording IDs. Local inputs cannot be combined with `--hrefs-file` or `--redownload`.
The pipeline processes supplied bytes without checking their identity against DANDI.

### 3. Set paths

```bash
mkdir -p /path/to/config/paths
cp imindbench/conf/paths/example.yaml /path/to/config/paths/local.yaml
```

The root directory name is arbitrary; readers validate the saved data version.
Set `dataset_root: /path/to/processed`, `dataset_dirname: neuroprobe_2025`,
and a writable `temporal_block_cache_dir`. BYD and PIPPI configs select their own
subdirectories under that root. Optionally set `preprocessed_split_cache_dir` to
share prepared features across compatible runs. Add model checkpoint paths only
when needed; omitted optional resources inherit packaged `null` defaults.

### 4. Run a first model

Run one CPU Logistic evaluation:

```bash
python -m imindbench.launch --dataset neuroprobev2 --model logistic --experiment decodable \
  --preprocessor temporal_block_multi_stft_2048Hz --task speech --target sub3_sess0 \
  --device cpu --paths local --config-dir /path/to/config --output-root /path/to/runs/logistic
```

This baseline needs no pretrained weights. Existing output JSONs are skipped.
Remote logging is disabled by default. For full experiments, see below. 

## Evaluate the complete benchmark

For processed 1.3.0, select `EXPERIMENT=decodable` or `default` and the
matching preprocessor below. Dataset scripts default to Logistic Multi-STFT on
All evaluable folds; edit the settings before running a different pairing.

We provide scripts to run for each dataset: 
| Script | What it does |
| --- | --- |
| [run_neuroprobev2.sh](scripts/run_neuroprobev2.sh) | NeuroprobeV2: within-session, sample efficiency and pooled training |
| [run_kelesbyd2024.sh](scripts/run_kelesbyd2024.sh) | BYD: within-session, sample efficiency and pooled training |
| [run_berezutskayapippi2022.sh](scripts/run_berezutskayapippi2022.sh) | PIPPI: within-session, sample efficiency and pooled training |

Open the script for your dataset. Each script defaults to the benchmark
recordings and all 15 tasks; the default model is Logistic with multi-STFT inputs.

| Setting | Where to edit it |
| --- | --- |
| Model and inputs | `MODEL` and `PREPROCESSOR` in the script; use the input table below |
| Evaluation cohort | `EXPERIMENT=decodable` or `EXPERIMENT=default` for processed 1.3.0 |
| Paths and evaluation selection | `CONFIG_DIR`, `OUTPUT_ROOT`, `TASKS` and `TARGET_ARGS` in the script |
| Pretrained checkpoints | `popt_checkpoint`, `brainbert_checkpoint`, `barista_checkpoint` or `diver_checkpoint` in `paths/local.yaml` |
| Model architecture and training hyperparameters | `imindbench/conf/model/<MODEL>.yaml` |

After configuring the selected model, run the dataset script:

```bash
bash scripts/run_neuroprobev2.sh
```

**Within-session runs the one pairing you selected** across the listed tasks
and targets. For processed 1.3.0, configure NeuroprobeV2 as:

```bash
MODEL=logistic
PREPROCESSOR=temporal_block_multi_stft_2048Hz
EXPERIMENT=decodable
```

`EXPERIMENT` selects the cohort independently of the model/input pairing:

- `decodable`: validation-selected Main cohort, with 315 subject/session/task
  units and 620 supported folds.
- `default`: all folds with valid class coverage, including low-count folds;
  585 units and 1,170 evaluable folds in the complete benchmark.

Main membership and scored folds are fixed across models. The >=10 examples per
class/split rule applies to Main selection; it is not a runtime exclusion for All.
Challenge contains the remaining 550 folds. The packaged Main folder is
`processed_1.3.0`. See the
[cohort definition](imindbench/decodable_subject_sessions/processed_1.3.0/README.md).

Training hyperparameters live in the model YAML. Supported inputs are:

| Models | Input preprocessing |
| --- | --- |
| Logistic, MLP, CNN | Multi-STFT or 500 Hz waveforms |
| HTNet | 500 Hz waveforms |
| PopT-v2 (`popt` config) | Multi-STFT matching its checkpoint |
| BaRISTA | 2048 Hz waveforms with robust scaling and per-window normalization |
| DIVER-1 | Filtered 500 Hz waveforms |

Version 0.2.0 removes the 15-second raw context and crop stages because they
can read across split boundaries. Replace `wav_diver_*` with the DIVER recipe
below. For `wav_hpf_*` and `wav_nohpf_*`, use `temporal_block_wav_2048Hz`
(Neuroprobe), `temporal_block_wav_1000Hz` (BYD), or `pippi_temporal_block_wav_50hz`
(PIPPI). Filtering and normalization can differ. Use v0.1.1 for historical runs.

For processed 1.3.0, use these preprocessor configs:

| Dataset | Multi-STFT (Logistic/MLP/CNN/PopT) | DIVER (500 Hz) | BaRISTA (2048 Hz) |
| --- | --- | --- | --- |
| Neuroprobe | `temporal_block_multi_stft_2048Hz` | `temporal_block_diver_2048to500Hz` | `temporal_block_barista_2048Hz` |
| BYD | `temporal_block_multi_stft_1000Hz` | `temporal_block_diver_1000to500Hz` | `temporal_block_barista_1000to2048Hz` |
| PIPPI | `pippi_temporal_block_multi_stft_50hz` | `pippi_temporal_block_diver_50hz` | `pippi_temporal_block_barista_50hz` |

Prepared data 1.3.0 supports binary within-session and pooled-training evaluation.
Each recipe filters the train/validation/test blocks independently before
extracting target windows. PIPPI uses 50 Hz notch harmonics. DIVER inputs are
resampled to 500 Hz; BaRISTA uses 2048 Hz inputs, training-fitted robust scaling,
and per-window channel/time normalization. Other 500 Hz waveform models use
`temporal_block_wav_1000Hz`, `temporal_block_wav_2048Hz`, or
`pippi_temporal_block_wav_50hz`.

Within-session evaluation is enabled by default. Each script also provides a
commented sample-efficiency command for any supported model, using
training fractions 1, 1/2, 1/4, 1/8 and 1/16. Both commands use `EXPERIMENT` to
select All (`default`) or Main (`decodable`). Fractions select training windows only;
validation/test and Main membership stay fixed. Use the selected model's preprocessing
recipe and keep its training budget explicit.

#### Run within-dataset or multi-dataset transfer

Open the script for the **target dataset**. Both transfer commands use Main
(`--experiment decodable`) regardless of the script's `EXPERIMENT` setting.

| Command block | Training data |
| --- | --- |
| Within-dataset | Target session and eligible sessions from the same dataset |
| Multi-dataset | Target session and eligible sessions across Neuroprobe Lite, BYD Full and PIPPI High-cov |

1. Set `MODEL=popt` and use the target's Multi-STFT preset from the table above.
   Set `popt_checkpoint` in `paths/local.yaml`. For multi-dataset runs, prepare all
   three datasets under the same `dataset_root`, including the selected Main
   donor recordings described in [Prepare data](#2-prepare-data).
2. Comment out the entire **Within-session** command. Uncomment the command
   from `python -m imindbench.launch` through `--output-group` in **one** transfer
   block. Leave Sample efficiency commented out.
3. Add `--dry-run` after `imindbench.launch` to preview the jobs. Run the script
   from the repository root, for example `bash scripts/run_kelesbyd2024.sh` for
   a BYD target. Remove `--dry-run` and rerun to start training.

Both commands keep all target training windows and cap each donor session at
the target count (`dataset.max_train_samples_per_subject=auto`). Donors must
qualify for Main on the current task and fold. Validation and test use only
the target recording.

Other models can opt in with `model.supports_multi_layout: true` when their
readout and attention correctly handle different electrode layouts and padding.
The current BaRISTA and DIVER heads support within-session training only.

**The complete target grid has 15 tasks × 39 subject/session pairs = 585
evaluations per model/input pairing**, before cohort selection and folds.

- Covers the benchmark selection, not every recording in the original datasets.
- `default` keeps the full target grid; `decodable` applies the Main manifest.

<details>
<summary>Smaller runs and cohort details</summary>

**Smaller runs and settings**

- For a Neuroprobe smoke test, set `TASKS=(onset)` and `TARGET_ARGS=(--target sub1_sess1)`.
  Leave `TARGET_ARGS=()` to use the default recordings. The grid accepts multiple
  subject/session pairs after `--target`.
- Set training options such as `max_iter` in the model YAML.
  PyTorch `training_mode` accepts `epoch_based` or `steps_based` (default:
  `epoch_based`); `optimizer` names are case-sensitive PyTorch optimizer classes
  such as `Adam`, `AdamW` or `SGD` (default: `Adam`). Invalid names fail before
  evaluation instead of silently selecting a different training setup.
- Logistic, MLP, CNN and all HTNet model configs use `tol: 1e-4` across inputs.
  Logistic uses it for optimizer convergence; epoch-based Torch training uses
  it as the minimum validation-score improvement (ROC AUC by default) to save
  a checkpoint and reset early-stopping patience. Model YAMLs own this setting;
  the bundled experiment presets inherit it.
- `runtime.deterministic: true` requests deterministic Torch execution for all
  inputs. Set it to `false` to opt out.
- Store checkpoint paths in `paths/local.yaml`. DIVER also needs a writable
  `diver_shape_cache_dir` in that same file.
- Scripts run each enabled block serially and skip valid existing output JSONs.
  If a block reports failures, the script stops before the next block.
- Use a new output root after changing settings.

The shared runtime config defaults to 4 data-loader workers, pinned memory,
persistent workers, and 6 preprocessing Torch threads for every model/input pairing.
Adjust `runner.num_workers`, `runner.pin_memory`, `runner.persistent_workers`,
and `runtime.preprocess_torch_num_threads` for your machine.

`runtime.sklearn_num_threads` limits BLAS/OpenMP threads during Logistic fitting
(default: 4); smaller existing thread limits are preserved.

**Preprocessing and data compatibility**

Use the block-filter recipes above with processed 1.3.0 recordings. The loader
requires `brainset.derived_version=1.3.0` and validated temporal metadata.
Window slicing uses `ceil`; validation and test remain separate. Use a distinct
output root after changing preprocessing or cohort selection.

**Dataset subsets**

| Dataset | Default subset |
| --- | --- |
| NeuroprobeV2 | `lite` |
| BYD | `full` |
| PIPPI, including DIVER | `high-cov` |

Subset tiers select eligible recordings and prepared splits; `TASKS` and `TARGET_ARGS`
select the evaluation grid. For the listed PIPPI within-session targets,
`high-cov` and `full` use identical splits and channels.

BaRISTA's model config selects Destrieux brain-area metadata; DIVER's selects
MNI coordinates. Their model YAMLs supply the required settings automatically.

**Custom cohorts**

Use `--experiment decodable` with `--decodable-rule NAME` or
`--decodable-dir /path/to/manifests` to select a custom native cohort. Provider
JSONs must declare `derived_version: "1.3.0"` and give explicit
`supported_folds` for every selected subject/session. Original manifests are
rejected, including when supplied through a custom path. Main membership and
fold masks come from the manifest; no automatic training-sample cap is applied.

</details>

## Pretrained weights

Store model weights outside the checkout and configure their absolute paths.
Model dependencies are included in the installation above.

| Model | Weights | Configuration |
| --- | --- | --- |
| PopT-v2 | Available upon request. | `paths.popt_checkpoint` |
| BrainBERT | [Official weights ZIP](https://drive.google.com/file/d/14ZBOafR7RJ4A6TsurOXjFVMXiVH6Kd_Q/view?usp=sharing), linked by the [upstream project](https://github.com/czlwang/BrainBERT#using-brainbert-embeddings) | `paths.brainbert_checkpoint` |
| BaRISTA | Available upon request. | `paths.barista_checkpoint` |
| DIVER-1 | [Official iEEG checkpoint](https://drive.google.com/file/d/1svTMyxABZ-9kvk-BiiZ6-2sNyZ5io8mg/view), linked by the [upstream project](https://github.com/DIVER-Project/DIVER-1#weights) | `paths.diver_checkpoint` and writable `paths.diver_shape_cache_dir` |

<details>
<summary>Checkpoint compatibility and DIVER configuration</summary>

| Model | Compatibility notes |
| --- | --- |
| PopT-v2 | Use the multi-STFT weights shared upon request. Accepts `model_cfg`/`model` or `config`/`model_state` checkpoint dictionaries. |
| BrainBERT | Expects the upstream `model_cfg`/`model` format. |
| BaRISTA | Use the weights shared upon request and prepared Destrieux metadata. The `barista` preset selects `localization_Destrieux` for NeuroprobeV2 or `label_destrieux` for BYD/PIPPI. |

For DIVER, select its table entry and add these fields to `paths/local.yaml`:

```yaml
diver_checkpoint: /path/to/ieeg_checkpoint.pt
diver_shape_cache_dir: /path/to/diver_shapes
```

- **Default architecture:** width 256, depth 12, patch size 50; DeepSpeed `module` format.
- **Other checkpoints:** match their architecture. Set `model.deepspeed_pth_format=false`
  for `model_state_dict` format.
- Record the checkpoint hash with your results.

</details>

## Customize

You can develop and evaluate your own models in a fork of this repository.
To contribute your changes upstream, add tests, run the
[development checks](#development-checks), and open a pull request.

```text
brainsets prepare <local pipeline> --local → prepared recordings and labels → dataset task/split
  → preprocessor chain → model training/evaluation → result JSON and logs
```

| What to change | Location |
| --- | --- |
| Dataset and split settings | `imindbench/conf/dataset/` |
| Model settings / implementation | `imindbench/conf/model/` / `imindbench/models/` |
| Preprocessing settings / implementation | `imindbench/conf/preprocessor/` / `imindbench/preprocessors/` |
| Cohort / runtime presets | `imindbench/conf/experiment/` / `imindbench/conf/runtime/` |
| Task and recording selections | `TASKS` and `TARGET_ARGS` in each dataset script |
| Launching / single evaluation | `imindbench/launch.py` / `imindbench/run_eval.py` |

Preparation pipelines and their packaged labels/atlas assets live under
`imindbench/pipeline/`; dataset views live under `imindbench/datasets/`.
TorchBrain supplies the generic data containers and Brainsets local runner.

To adjust an existing model, copy its YAML to `config/model/diver_custom.yaml`,
edit it, and select `--model diver_custom`. Keep `model.name` set to the registered
implementation.

<details>
<summary>Change settings with a small YAML file</summary>

Create `/path/to/config/experiment/my_trial.yaml`:

```yaml
# @package _global_
defaults:
  - decodable
  - _self_
model:
  max_iter: 20
  learning_rate: 0.001
```

Select it through the generic launcher:

```bash
imindbench-grid --dataset neuroprobev2 --model mlp --preprocessor temporal_block_multi_stft_2048Hz --experiment my_trial --task speech --target sub3_sess0 --device cuda:0 --config-dir /path/to/config --paths local --output-root /path/to/runs/my_trial
```

Keep model settings in the YAML file so the configuration is easy to review and
reuse. Dataset scripts select the model, preprocessor and experiment; use
`imindbench-grid` for new combinations.

</details>

<details>
<summary>Compare preprocessors using a baseline model</summary>

Select a different preprocessor config while keeping the model, task and unit
selection fixed. This runs Logistic on one NeuroprobeV2 task/recording:

```bash
imindbench-grid --dataset neuroprobev2 --model logistic --preprocessor temporal_block_wav_2048Hz --experiment decodable --task speech --target sub3_sess0 --device cpu --config-dir /path/to/config --paths local --output-root /path/to/runs/waveform
```

- Repeat with `--preprocessor temporal_block_multi_stft_2048Hz` and a different output root.
- Use the matching 1000 Hz config for BYD and the 50 Hz-notch PIPPI config for PIPPI.
- For a custom chain, copy a compatible YAML to
  `/path/to/config/preprocessor/my_chain.yaml`, edit `chain`, and select
  `--preprocessor my_chain`.

</details>

<details>
<summary>Add your own model</summary>

1. Add `imindbench/models/my_model.py` and register it with `@register_model("my_model")`.
   Modules in this directory are discovered automatically.
2. Implement the interface for your model type:

| Type | Starting point | Interface |
| --- | --- | --- |
| PyTorch | `mlp_model.py` | Subclass `TorchBaseModel`; implement `_create_network(input_shape, n_classes)` and `build_model(input_shape, n_classes, device=None)`. The runner owns training. |
| sklearn | `logistic_model.py` | Implement `fit` and `predict_proba`, set `classes_`, and use `prepare_batch` if input adaptation is needed. Probabilities must follow `classes_` order. |

3. Add `imindbench/conf/model/my_model.yaml` with `name: my_model`, required
   `backend: torch` or `backend: sklearn`, input requirements and training settings.
   The backend selects the runner and batch handling independently of the model name;
   the launcher applies `--device` only to Torch models. Set `supports_multi_layout: true`
   only for models that support joint training across electrode layouts.
4. Select `--model my_model` with the dataset, preprocessor and path arguments
   from the custom experiment example.

Start with one task/target and check input shapes and class probabilities.
Restore the full task list and `TARGET_ARGS=()` for the benchmark grid.
Repeat for all three datasets with matching preprocessors.

</details>

<details>
<summary>Add your own preprocessor</summary>

Add a module under `imindbench/preprocessors/` and register its class. For example:

```python
from imindbench.preprocessors import register_preprocessor
from imindbench.preprocessors.base_preprocessor import BasePreprocessor

@register_preprocessor("gain")
class GainPreprocessor(BasePreprocessor):
    def transform_samples(self, samples):
        return [{**sample, "x": sample["x"] * self.cfg.factor} for sample in samples]
```

- Add `- {name: gain, factor: 2.0}` to a copied preprocessor chain.
- Preserve sample metadata; keep shapes, channel labels and coordinates aligned.
- For transforms that learn statistics, use `execution_type = "fold_fit_transform"`
  and implement `fit_split`, `get_state`, `set_state` and `reset_state`.
  Fit on training data only.
- See `standardization_preprocessor.py` for a stateful example.

</details>

## Outputs

Each run saves `population_*.json`, its Hydra configuration in `.hydra/config.yaml`,
and `provenance.json` with code identities, configuration and checkpoint checksums.
Commit custom model code before sharing results.
The grid launcher also saves `launch.json` and `launcher.log`.

| Situation | Behavior |
| --- | --- |
| Valid output JSON exists | Skip the evaluation |
| Output JSON is missing or malformed | Restart the evaluation; no checkpoint resume |
| Settings change | Use a new output root; existing results are reused by filename |
| Concurrent launchers | Use separate output roots |

The launcher accepts `--dry-run` to preview commands or `--count` to count evaluations.

## Development checks

```bash
python -m pip install -e '.[models,dev]'
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

Some model checks require optional dependencies. Report any skipped checks.

See [LICENSE.txt](LICENSE.txt) and [third-party notices](THIRD_PARTY.md).
BaRISTA retains its [upstream license](LICENSES/BaRISTA-LICENSE.md).
PopT retains its [upstream MIT license](LICENSES/PopT-LICENSE.txt), with separate
terms for tutorial, PyTorch, and SciPy portions described in the third-party notices.
DIVER-1 retains its [upstream MIT license](LICENSES/DIVER-1-LICENSE.txt), with
separate Apache-2.0 terms for uni2ts portions described in the third-party notices.

## Citation

```bibtex
@misc{chau2026imindbench,
  title={{iMINDBench}: {iEEG} Multi-Institution Neural Decoding Benchmark},
  author={Geeling Chau and Saba Hashemi and Yonghyeon Gwon and Eshani Patel and Jan DeWitt and Christopher Wang and Andrii Zahorodnii and Sabera J Talukder and Danny Dongyeop Han and Chun Kee Chung and Maryam M Shanechi and Yisong Yue},
  year={2026},
  eprint={2609.18104},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={http://arxiv.org/abs/2609.18104},
}
```
