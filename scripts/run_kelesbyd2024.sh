#!/usr/bin/env bash
set -euo pipefail

# Edit this file, then run: bash scripts/run_kelesbyd2024.sh
# One model/input pairing across every task and subject/session listed below.
# Configure checkpoints and model settings in YAML; see README.md.
# Uses processed 1.2.0 and this release's temporal preprocessing.
# EXPERIMENT=default evaluates All; decodable selects the fixed Main cohort.

# ── Model and input settings ───────────────────────────────────────────────────
# Valid combinations (names refer to YAML configs under imindbench/conf/):
# MODEL              PREPROCESSOR                                       EXPERIMENT
# logistic/mlp/cnn    temporal_block_multi_stft_1000Hz                   default
# logistic/mlp/cnn    temporal_block_wav_1000Hz                          default
# htnet_500Hz         temporal_block_wav_1000Hz                          default
# popt (PopT-v2)      temporal_block_multi_stft_1000Hz                   default
# barista             temporal_block_barista_1000to2048Hz                default
# diver               temporal_block_diver_1000to500Hz                   default
MODEL=logistic
PREPROCESSOR=temporal_block_multi_stft_1000Hz
EXPERIMENT=default                  # default (All) or decodable (Main).

# ── Paths, tasks and subject/session pairs ─────────────────────────────────────
DATASET=kelesbyd2024
CONFIG_DIR="/path/to/config"          # Contains paths/local.yaml.
OUTPUT_ROOT="/path/to/runs/kelesbyd2024"

TASKS=(
  onset speech volume delta_volume pitch
  word_index word_gap gpt2_surprisal word_head_pos word_part_speech
  word_length global_flow local_flow frame_brightness face_num
)
TARGETS=(
  sub41_sess1 sub41_sess2 sub42_sess1 sub42_sess2
  sub43_sess1 sub43_sess2 sub44_sess1 sub47_sess1
  sub47_sess2 sub48_sess1 sub48_sess2 sub49_sess1
  sub49_sess2 sub51_sess1 sub51_sess2 sub53_sess1
  sub53_sess2 sub54_sess1 sub54_sess2 sub55_sess1
  sub55_sess2 sub56_sess1 sub56_sess2 sub57_sess1
  sub57_sess2 sub58_sess1 sub60_sess1 sub62_sess1
  sub62_sess2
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
