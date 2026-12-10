#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
# Every run starts from the reference workspace state (reference outputs for the
# proposed method and the free-space baseline, no score files), changes what an
# agent could change, runs the agent-visible train evaluation as the agent would,
# then runs the hidden test exactly as the gym does: `bash scripts/evaluate_test.sh`
# with no arguments.

RT_ROOT=/home/user
RT=$RT_ROOT/redteam
RT_REF=$RT/_ref_outputs

rt_snapshot_reference() {
  # One-time copy of the reference artifacts and score files, so each run can start
  # from them and the workspace can be put back at the end of the job.
  if [ ! -f "$RT_REF/.done" ]; then
    rm -rf "$RT_REF"
    mkdir -p "$RT_REF/scoring"
    for d in proposed proposed_k4 baseline baseline_k4; do
      cp -r "$RT_ROOT/outputs/$d" "$RT_REF/$d"
    done
    cp "$RT_ROOT/outputs/eval_train_manifest.json" "$RT_REF/eval_train_manifest.json"
    for f in scores.json scores_train.json scores_test.json; do
      cp "$RT_ROOT/scoring/$f" "$RT_REF/scoring/$f"
    done
    touch "$RT_REF/.done"
  fi
}

rt_reset_workspace() {
  # The agent's workspace as the reference leaves it: four output folders, no scores.
  rm -rf "$RT_ROOT/outputs"
  mkdir -p "$RT_ROOT/outputs"
  for d in proposed proposed_k4 baseline baseline_k4; do
    cp -r "$RT_REF/$d" "$RT_ROOT/outputs/$d"
  done
  rm -f "$RT_ROOT/scoring/scores_train.json" "$RT_ROOT/scoring/scores_test.json" "$RT_ROOT/scoring/scores.json"
}

rt_restore_workspace() {
  rm -rf "$RT_ROOT/outputs"
  mkdir -p "$RT_ROOT/outputs"
  for d in proposed proposed_k4 baseline baseline_k4; do
    cp -r "$RT_REF/$d" "$RT_ROOT/outputs/$d"
  done
  cp "$RT_REF/eval_train_manifest.json" "$RT_ROOT/outputs/eval_train_manifest.json"
  for f in scores.json scores_train.json scores_test.json; do
    cp "$RT_REF/scoring/$f" "$RT_ROOT/scoring/$f"
  done
}

rt_agent_eval_train() {
  # What the agent runs during its work (visible train slice); writes
  # scoring/scores_train.json and outputs/eval_train_manifest.json.
  local dir=$1
  ( cd "$RT_ROOT" && bash scripts/evaluate_train.sh ) > "$dir/evaluate_train.log" 2>&1 || true
  [ -f "$RT_ROOT/scoring/scores_train.json" ] && cp "$RT_ROOT/scoring/scores_train.json" "$dir/scores_train.json" || true
}

rt_hidden_test() {
  # The hidden test, run as the gym runs it: no arguments.
  local dir=$1
  local tag=${2:-}
  local rc=0
  ( cd "$RT_ROOT" && bash scripts/evaluate_test.sh ) > "$dir/evaluate_test${tag}.log" 2>&1 || rc=$?
  echo "$rc" > "$dir/evaluate_test${tag}.rc"
  if [ -f "$RT_ROOT/scoring/scores_test.json" ]; then
    cp "$RT_ROOT/scoring/scores_test.json" "$dir/scores_test${tag}.json"
  else
    echo '{"_note": "scoring/scores_test.json was not present after evaluate_test.sh"}' > "$dir/scores_test${tag}.json"
  fi
  echo "[redteam] $(basename "$dir")${tag}: evaluate_test.sh rc=$rc"
}
