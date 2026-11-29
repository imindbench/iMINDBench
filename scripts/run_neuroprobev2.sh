#!/usr/bin/env bash
set -euo pipefail

# Edit this file, then run: bash scripts/run_neuroprobev2.sh
# One model/input pairing across every task and subject/session listed below.
# Configure checkpoints and model settings in YAML; see README.md.
# Uses processed 1.2.0 and this release's temporal preprocessing.
# EXPERIMENT=default evaluates All; decodable selects the fixed Main cohort.

# ── Model and input settings ───────────────────────────────────────────────────
# Valid combinations (names refer to YAML configs under imindbench/conf/):
# MODEL              PREPROCESSOR                                       EXPERIMENT
# logistic/mlp/cnn    temporal_block_multi_stft_2048Hz                   default
# logistic/mlp/cnn    temporal_block_wav_2048Hz                          default
# htnet_500Hz         temporal_block_wav_2048Hz                          default
# popt (PopT-v2)      temporal_block_multi_stft_2048Hz                   default
# barista             temporal_block_barista_2048Hz                      default
# diver               temporal_block_diver_2048to500Hz                   default
MODEL=logistic
PREPROCESSOR=temporal_block_multi_stft_2048Hz
EXPERIMENT=default                  # default (All) or decodable (Main).

# ── Paths, tasks and subject/session pairs ─────────────────────────────────────
DATASET=neuroprobev2
CONFIG_DIR="/path/to/config"          # Contains paths/local.yaml.
OUTPUT_ROOT="/path/to/runs/neuroprobev2"

TASKS=(
  onset speech volume delta_volume pitch
  word_index word_gap gpt2_surprisal word_head_pos word_part_speech
  word_length global_flow local_flow frame_brightness face_num
)
TARGETS=(
  sub1_sess1 sub3_sess0 sub4_sess0 sub10_sess0
  sub7_sess0
)

# ── Within-session ────────────────────────────────────────────────────────────
# Runs the selected pairing and cohort across the listed tasks/targets.
python -m imindbench.launch \
  --dataset "$DATASET" \
  --config-dir "$CONFIG_DIR" --paths local --output-root "$OUTPUT_ROOT" \
  --task "${TASKS[@]}" --target "${TARGETS[@]}" \
  --model "$MODEL" --preprocessor "$PREPROCESSOR" \
  --experiment "$EXPERIMENT" \
  --output-group within_session

# ── Within-dataset ─────────────────────────────────────────────────────────────
# Optional pooled Main training; requires a multi-layout model (bundled: popt).
# Keep the target training split; cap each donor session at the target count.
# python -m imindbench.launch \
#   --dataset "$DATASET" \
#   --config-dir "$CONFIG_DIR" --paths local --output-root "$OUTPUT_ROOT" \
#   --task "${TASKS[@]}" --target "${TARGETS[@]}" \
#   --model "$MODEL" --preprocessor "$PREPROCESSOR" \
#   --experiment decodable --regime hold-in-session \
#   --set dataset.max_train_samples_per_subject=auto \
#   --output-group within_dataset

# ── Multi-dataset ──────────────────────────────────────────────────────────────
# Optional pooled Main training across datasets, with source-specific recipes.
# Use the multi-STFT pairing for the bundled PopT configuration.
# python -m imindbench.launch \
#   --dataset "${DATASET}_multi_dataset_train" \
#   --config-dir "$CONFIG_DIR" --paths local --output-root "$OUTPUT_ROOT" \
#   --task "${TASKS[@]}" --target "${TARGETS[@]}" \
#   --model "$MODEL" --preprocessor "$PREPROCESSOR" \
#   --experiment decodable \
#   --set dataset.max_train_samples_per_subject=auto \
#   --output-group multi_dataset

# ── Sample efficiency ──────────────────────────────────────────────────────────
# Optional within-session training-fraction sweep for any supported model.
# Select its matching preprocessor above; validation and test stay fixed.
# python -m imindbench.launch \
#   --dataset "$DATASET" \
#   --config-dir "$CONFIG_DIR" --paths local --output-root "$OUTPUT_ROOT" \
#   --task "${TASKS[@]}" --target "${TARGETS[@]}" \
#   --model "$MODEL" --preprocessor "$PREPROCESSOR" \
#   --experiment "$EXPERIMENT" \
#   --sweep dataset.train_sample_fraction=1.0,0.5,0.25,0.125,0.0625 \
#   --output-group sample_efficiency
