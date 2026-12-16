#!/usr/bin/env bash
set -euo pipefail

# Edit this file, then run: bash scripts/run_berezutskayapippi2022.sh
# One model/input pairing across the selected tasks and recordings.
# Configure checkpoints and model settings in YAML; see README.md.
# Uses processed 1.3.0 and this release's temporal preprocessing.
# EXPERIMENT selects All (default) or Main (decodable) for within-session and sample efficiency.
# For transfer only, set MODEL=popt with Multi-STFT, comment out the within-session
# command and uncomment either pooled command below. Both use Main.

# ── Model and input settings ───────────────────────────────────────────────────
# Valid combinations (names refer to YAML configs under imindbench/conf/):
# MODEL              PREPROCESSOR                                       EXPERIMENT
# logistic/mlp/cnn    pippi_temporal_block_multi_stft_50hz               default
# logistic/mlp/cnn    pippi_temporal_block_wav_50hz                      default
# htnet_500Hz         pippi_temporal_block_wav_50hz                      default
# popt (PopT-v2)      pippi_temporal_block_multi_stft_50hz               default
# barista             pippi_temporal_block_barista_50hz                  default
# diver               pippi_temporal_block_diver_50hz                    default
MODEL=logistic
PREPROCESSOR=pippi_temporal_block_multi_stft_50hz
EXPERIMENT=default                  # default (All) or decodable (Main).

# ── Paths, tasks and subject/session pairs ─────────────────────────────────────
DATASET=berezutskayapippi2022
CONFIG_DIR="/path/to/config"          # Contains paths/local.yaml.
OUTPUT_ROOT="/path/to/runs/berezutskayapippi2022"

TASKS=(
  onset speech volume delta_volume pitch
  word_index word_gap gpt2_surprisal word_head_pos word_part_speech
  word_length global_flow local_flow frame_brightness face_num
)
# Leave empty for benchmark defaults, or select recordings with --target.
TARGET_ARGS=()  # Example: TARGET_ARGS=(--target sub1_sess1)

# ── Within-session ────────────────────────────────────────────────────────────
# Runs the selected pairing and cohort across the selected tasks and recordings.
python -m imindbench.launch \
  --dataset "$DATASET" \
  --config-dir "$CONFIG_DIR" --paths local --output-root "$OUTPUT_ROOT" \
  --task "${TASKS[@]}" "${TARGET_ARGS[@]}" \
  --model "$MODEL" --preprocessor "$PREPROCESSOR" \
  --experiment "$EXPERIMENT" \
  --output-group within_session

# ── Within-dataset ─────────────────────────────────────────────────────────────
# Optional pooled Main training; requires a multi-layout model (bundled: popt).
# Keep the target training split; cap each donor session at the target count.
# python -m imindbench.launch \
#   --dataset "$DATASET" \
#   --config-dir "$CONFIG_DIR" --paths local --output-root "$OUTPUT_ROOT" \
#   --task "${TASKS[@]}" "${TARGET_ARGS[@]}" \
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
#   --task "${TASKS[@]}" "${TARGET_ARGS[@]}" \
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
#   --task "${TASKS[@]}" "${TARGET_ARGS[@]}" \
#   --model "$MODEL" --preprocessor "$PREPROCESSOR" \
#   --experiment "$EXPERIMENT" \
#   --sweep dataset.train_sample_fraction=1.0,0.5,0.25,0.125,0.0625 \
#   --output-group sample_efficiency
