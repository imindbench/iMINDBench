#!/usr/bin/env bash
set -euo pipefail

# Edit this file, then run: bash scripts/run_neuroprobev2.sh
# One model/input pairing across the selected tasks and recordings.
# Configure checkpoints and model settings in YAML; see README.md.
# Uses processed 1.3.0 and this release's temporal preprocessing.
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

# ── Sample efficiency ──────────────────────────────────────────────────────────
# Optional within-session sweep of the selected model, using training data only.
# Supported: logistic, mlp, cnn or popt, with the matching multi-STFT table entry.
# python -m imindbench.launch \
#   --dataset "$DATASET" \
#   --config-dir "$CONFIG_DIR" --paths local --output-root "$OUTPUT_ROOT" \
#   --task "${TASKS[@]}" "${TARGET_ARGS[@]}" \
#   --model "$MODEL" --preprocessor "$PREPROCESSOR" \
#   --experiment "$EXPERIMENT" \
#   --sweep dataset.train_sample_fraction=1.0,0.5,0.25,0.125,0.0625 \
#   --output-group sample_efficiency
