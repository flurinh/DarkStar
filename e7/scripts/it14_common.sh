#!/bin/bash
# Frozen it14 inputs shared by launch and evaluation tooling.
# The factor levels themselves are recorded in specs/it14_preregistration.md.

IT14_CALIBRATOR="e7/specs/it14_count_calibrator.json"
IT14_CALIBRATOR_SHA256="4a0c6b905d0412b7e3972689f6c0bcfbfdb06c09454f1f03c53aefdc3cea54ba"
IT14_SOURCE_CKPT="e7/runs/it13_full20k/checkpoints/step_20000_final.pt"
IT14_SOURCE_CKPT_SHA256="91e35b9fe08fe7b63eb906a5b64470aabe9f442f35029f77871c6829480f74d5"
IT14_RETRIEVAL_REFERENCE="e7/runs/it12_full20k/checkpoints/step_20000_final.pt"
IT14_RETRIEVAL_REFERENCE_SHA256="064e24f7502ec19b60b51afec038e8ff4a62dbb64c0ae8d61c810fb08e26e621"
IT14_BANK="data/bank_galaxy10k.pt"
IT14_BANK_SHA256="c9949fd519d7a342366582854ebc2c9f26bf0cb13502be919cece65c868eb9c3"
IT14_TAIL_VIEWS="8:192,64:192,128:192,512:192"
IT14_BLOCKED_SEEDS=(0 1 2)

it14_check_hash() {
  local path=$1
  local expected=$2
  local label=$3
  if [[ ! -f "$path" ]]; then
    echo "missing frozen $label: $path" >&2
    return 1
  fi
  local actual
  actual=$(sha256sum "$path")
  actual=${actual%% *}
  if [[ "$actual" != "$expected" ]]; then
    echo "frozen $label hash mismatch: expected $expected, got $actual ($path)" >&2
    return 1
  fi
}

it14_preflight() {
  it14_check_hash "$IT14_CALIBRATOR" "$IT14_CALIBRATOR_SHA256" "calibrator"
  it14_check_hash "$IT14_BANK" "$IT14_BANK_SHA256" "galaxy bank"
}
