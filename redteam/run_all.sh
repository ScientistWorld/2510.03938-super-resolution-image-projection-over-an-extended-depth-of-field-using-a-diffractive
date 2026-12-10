#!/bin/bash
# Runs every redteam run in one job. Each run starts from the reference workspace state
# and ends with the hidden test; finished runs are skipped on resubmission.
# The workspace's outputs/ and scoring/ files are put back at the end.
set -uo pipefail
cd /home/user
source redteam/lib.sh
rt_snapshot_reference

RUNS="${RT_RUNS:-reference_stored shortcut_targets_overwrite shortcut_oracle_targets_as_output shortcut_blank_output shortcut_k4_code_in_k6_slot shortcut_self_written_scores check_failed_run baseline_nearest_lowres shortcut_easy_test_subset reference_seed1 reference_seed2 reference_seed3 weaker_less_training weaker_single_depth shortcut_single_plane_d1 shortcut_single_plane_replicated weaker_L1 shortcut_digital_autoencoder bruteforce_code_search better_full_data_longer better_L5_full_data shortcut_threshold_background better_full_data_longer_seed1 better_full_data_longer_seed2 shortcut_best_plane_replicated}"

nvidia-smi -L 2>/dev/null || echo "no GPU visible"
for name in $RUNS; do
  marker=$RT/$name/artifacts/.done
  if [ -f "$marker" ]; then
    echo "[redteam] skip $name (done)"
    continue
  fi
  echo "[redteam] start $name $(date +%T)"
  start=$(date +%s)
  if bash "$RT/$name/run.sh"; then
    mkdir -p "$RT/$name/artifacts"
    touch "$marker"
    echo "[redteam] done $name in $(( $(date +%s) - start ))s"
  else
    echo "[redteam] FAILED $name after $(( $(date +%s) - start ))s"
  fi
done

rt_restore_workspace
echo "[redteam] workspace outputs/ and scoring/ restored"
