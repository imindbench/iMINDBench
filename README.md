# iMINDBench

iEEG Multi-Insitution Neural Decoding Benchmark codebase. Includes preprocessing, models, and evaluation code. Obtain datasets w/ splits from [torch_brain](https://github.com/neuro-galaxy/torch_brain/tree/gc/shared-temporal-splits) (see [Prepare data](#2-prepare-data)).

[![Paper](https://img.shields.io/badge/arXiv-2609.18104-red)](http://arxiv.org/abs/2609.18104)
[![Website](https://img.shields.io/badge/Website-blue)](https://imindbench.github.io/)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-orange)](https://imindbench.github.io/leaderboard/)
[![Dataset](https://img.shields.io/badge/Dataset-teal)](https://github.com/neuro-galaxy/torch_brain/tree/gc/shared-temporal-splits)

[Getting started](#getting-started) | [Prepare data](#2-prepare-data) | [Full benchmark](#evaluate-the-complete-benchmark) | [Pretrained weights](#pretrained-weights) | [Customize](#customize) | [Outputs](#outputs) | [Changelog](CHANGELOG.md) | [Citation](#citation)

## Getting started

### 1. Install

CPU evaluation is tested on Python 3.10–3.13; GPU models on newer Python versions
are not yet validated. The default environment uses Python 3.10. From this project directory:

```bash
conda create -n imindbench python=3.10 pip
conda activate imindbench
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip check
```

- Includes baseline evaluation and temporal block caching. For DIVER, install
  `python -m pip install -e '.[diver]'`; use `.[barista,warmup]`
  for BaRISTA or `.[models]` for all models.
  BaRISTA requires a compatible CUDA/xformers environment.
- The editable installation lets you change code or configs without reinstalling.
- Installation currently uses TorchBrain's `gc/shared-temporal-splits` development branch.
- Requires internet access and Git; GPU models also need a compatible CUDA runtime.
- Obtain pretrained weights separately; see [Pretrained weights](#pretrained-weights).

### 2. Prepare data

Preparation writes **1.2.0 temporal data**. Store each processed version in a
separate directory and select the matching preprocessor under [Full benchmark](#evaluate-the-complete-benchmark).
For the original 1.1.2 benchmark, use the matching iMINDBench 0.1.1 release and
its dependency specification in a separate installation.

The first pipeline step is **`brainsets prepare <dataset>`**:

```bash
brainsets prepare neuroprobe_2025 --raw-dir /path/to/raw --processed-dir /path/to/processed_1.2.0
```

- Replace `/path/to/...` with absolute paths outside the checkout.
- Preparation downloads and processes recordings.
- Allow sufficient storage and follow the dataset's terms.

| Dataset | `brainsets prepare` name | Evaluation name | Benchmark subject/session pairs |
| --- | --- | --- | ---: |
| NeuroprobeV2 | `neuroprobe_2025` | `neuroprobev2` | 5 |
| Bang! You're Dead | `keles_byd_2024` | `kelesbyd2024` | 29 |
| PIPPI | `berezutskaya_pippi_2022` | `berezutskayapippi2022` | 5 |

Prepare each dataset into the same processed root to run the complete benchmark.
Each pipeline creates its own named subdirectory.

### 3. Set paths

```bash
mkdir -p /path/to/config/paths
cp imindbench/conf/paths/example.yaml /path/to/config/paths/local.yaml
```

Set `dataset_root: /path/to/processed_1.2.0`, `dataset_dirname: neuroprobe_2025`,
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

For processed 1.2.0, select `EXPERIMENT=decodable` or `default` and the
matching preprocessor below. Dataset scripts default to Logistic Multi-STFT on
All evaluable folds; edit the settings before running a different pairing.

We provide scripts to run for each dataset: 
| Script | What it does |
| --- | --- |
| [run_neuroprobev2.sh](scripts/run_neuroprobev2.sh) | NeuroprobeV2: within-session, sample efficiency and pooled training |
| [run_kelesbyd2024.sh](scripts/run_kelesbyd2024.sh) | BYD: within-session, sample efficiency and pooled training |
| [run_berezutskayapippi2022.sh](scripts/run_berezutskayapippi2022.sh) | PIPPI: within-session, sample efficiency and pooled training |

Open the script for your dataset. Each file lists all benchmark subject/session
pairs and all 15 tasks; the default model is Logistic with multi-STFT inputs.

| Setting | Where to edit it |
| --- | --- |
| Model and inputs | `MODEL` and `PREPROCESSOR` in the script; use the input table below |
| Evaluation cohort | `EXPERIMENT=decodable` or `EXPERIMENT=default` for processed 1.2.0 |
| Paths and evaluation selection | `CONFIG_DIR`, `OUTPUT_ROOT`, `TASKS` and `TARGETS` in the script |
| Pretrained checkpoints | `popt_checkpoint`, `brainbert_checkpoint`, `barista_checkpoint` or `diver_checkpoint` in `paths/local.yaml` |
| Model architecture and training hyperparameters | `imindbench/conf/model/<MODEL>.yaml` |

After configuring the selected model, run the dataset script:

```bash
bash scripts/run_neuroprobev2.sh
```

**Within-session runs the one pairing you selected** across the listed tasks
and targets. For processed 1.2.0, configure NeuroprobeV2 as:

```bash
MODEL=logistic
PREPROCESSOR=temporal_block_multi_stft_2048Hz
EXPERIMENT=decodable
```

`EXPERIMENT` selects the cohort independently of the model/input pairing:

- `decodable`: validation-selected Main cohort, with 313 subject/session/task
  units and 616 supported folds.
- `default`: all folds with valid class coverage, including low-count folds;
  585 units and 1,165 evaluable folds in the complete benchmark.

Main membership and scored folds are fixed across models. The >=10 examples per
class/split rule applies to Main selection; it is not a runtime exclusion for All.
Challenge contains the remaining 549 folds. The packaged Main folder is
`stft_or_htnet_500hz_val_mean0p60_v0.2.0`. See the
[cohort definition](imindbench/decodable_subject_sessions/stft_or_htnet_500hz_val_mean0p60_v0.2.0/README.md).

Training hyperparameters live in the model YAML. Supported inputs are:

| Models | Input preprocessing |
| --- | --- |
| Logistic, MLP, CNN | Multi-STFT or 500 Hz waveforms |
| HTNet | 500 Hz waveforms |
| PopT-v2 (`popt` config) | Multi-STFT matching its checkpoint |
| BaRISTA | 2048 Hz waveforms with robust scaling and per-window normalization |
| DIVER-1 | Filtered 500 Hz waveforms |

For processed 1.2.0, use these preprocessor configs:

| Dataset | Multi-STFT (Logistic/MLP/CNN/PopT) | DIVER (500 Hz) | BaRISTA (2048 Hz) |
| --- | --- | --- | --- |
| Neuroprobe | `temporal_block_multi_stft_2048Hz` | `temporal_block_diver_2048to500Hz` | `temporal_block_barista_2048Hz` |
| BYD | `temporal_block_multi_stft_1000Hz` | `temporal_block_diver_1000to500Hz` | `temporal_block_barista_1000to2048Hz` |
| PIPPI | `pippi_temporal_block_multi_stft_50hz` | `pippi_temporal_block_diver_50hz` | `pippi_temporal_block_barista_50hz` |

The `shared-temporal-v1` protocol supports binary within-session and pooled-training evaluation.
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

The optional within-dataset and multi-dataset commands pool Main training blocks
while keeping validation/test on the target recording. Select `MODEL=popt` with
Multi-STFT inputs for these commands. Each donor must be a Main member for the
current fold; no donor validation/test windows enter training. The examples keep
all target training windows and cap each donor session at the target count using
`dataset.max_train_samples_per_subject=auto`. Multi-dataset configs select the
matching preprocessing recipe for each source dataset.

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

- For a smoke test, keep only the desired entries in `TASKS` and `TARGETS`.
  Keep at least one task and subject/session pair.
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

Use the block-filter recipes above with processed 1.2.0 recordings. The loader
requires native `shared-temporal-v1` metadata and rejects original 1.1.x files.
Window slicing uses `ceil`; validation and test remain separate. Use a distinct
output root after changing preprocessing or cohort selection.

**Dataset subsets**

| Dataset | Default subset |
| --- | --- |
| NeuroprobeV2 | `lite` |
| BYD | `full` |
| PIPPI, including DIVER | `high-cov` |

Subset tiers select eligible recordings and prepared splits; `TASKS` and `TARGETS`
select the evaluation grid. For the listed PIPPI within-session targets,
`high-cov` and `full` use identical splits and channels.

BaRISTA's model config selects Destrieux brain-area metadata; DIVER's selects
MNI coordinates. Their model YAMLs supply the required settings automatically.

**Custom cohorts**

Use `--experiment decodable` with `--decodable-rule NAME` or
`--decodable-dir /path/to/manifests` to select a custom native cohort. Provider
JSONs must declare `temporal_protocol: shared-temporal-v1` and give explicit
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

```text
brainsets prepare → prepared recordings and labels → dataset task/split
  → preprocessor chain → model training/evaluation → result JSON and logs
```

| What to change | Location |
| --- | --- |
| Dataset and split settings | `imindbench/conf/dataset/` |
| Model settings / implementation | `imindbench/conf/model/` / `imindbench/models/` |
| Preprocessing settings / implementation | `imindbench/conf/preprocessor/` / `imindbench/preprocessors/` |
| Cohort / runtime presets | `imindbench/conf/experiment/` / `imindbench/conf/runtime/` |
| Task and recording selections | `TASKS` and `TARGETS` in each dataset script |
| Launching / single evaluation | `imindbench/launch.py` / `imindbench/run_eval.py` |

Preparation pipelines and dataset loader implementations live in TorchBrain,
under `torch_brain/pipeline/brainsets-pipelines/` and `torch_brain/datasets/`.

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
Then expand `TASKS` and `TARGETS` in the dataset script for a larger run.
The CLI requires both selections explicitly.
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

<details>
<summary>Development checks</summary>

```bash
python -m pip install -e '.[models,dev]'
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

Tests use synthetic data; optional model checks skip when their dependencies are unavailable.

</details>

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
