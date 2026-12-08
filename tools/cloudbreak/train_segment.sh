#!/usr/bin/env bash
# One resumable segment of a Cloudbreak training run, for the CI workflow
# (.github/workflows/cloudbreak-training.yml) and, with the same result, for a Linux shell.
#
# It works on a copy of the repository's project, so the versioned weights are never touched.
# ppokit-run does all the work with its existing options: the native engine chains the stages
# of curriculum.json; this script only prepares the copy, bounds the time and reads the verdict.
#
# Environment variables (all optional but RUN):
#   RUN               ppokit-run (default: build/release/PPOKit/ppokit-run)
#   PROJECT           project to copy (default: Examples/Cloudbreak/projects/Cloudbreak, the
#                     copilot; Examples/Cloudbreak/projects/CloudbreakPilot is the pilot)
#   WORK              working folder (default: build/cloudbreak-training); the copy is
#                     WORK/<name of the project's folder>
#   MODE              train (default) or smoke
#   SEGMENT           1 for the first segment of a run (default), 2, 3... for the next ones
#   MAX_MINUTES       training budget of the whole run, in minutes (default 300)
#   SEGMENT_MINUTES   budget of one segment, in minutes (default 300)
#   FROM_SCRATCH      true: the first segment ignores the copy's checkpoint (--fresh)
#   CONFIRM_ONLY      true: no training, the validation suite is the verdict
#   STAGE             train: last stage of the curriculum to pass (empty: all of it);
#                     smoke: the stage to exercise (empty: the last one of curriculum.json)
#   ENVIRONMENTS      environments of the collection (empty or 0: those of training.json)
#   START_STAGE       train, first segment: start at this stage of curriculum.json from the
#                     starting checkpoint's weights (restored, else the repository's), even when
#                     curriculum.json changed since it was saved (ppokit-run transfer)
#
# Checkpoints of an earlier segment or run are taken from WORK/restored/<name>/checkpoints
# when that folder exists (an unpacked artifact); they replace the copy's.
#
# Output: WORK/<name>/checkpoints (LATEST, BEST, reports, journal, stage reached, replay),
# WORK/training.log and WORK/evaluation.log; `finished=true|false` in $GITHUB_OUTPUT when set
# (false: budget and stages remain, a next segment should resume).
# Exit code: 0; 3 when the run ends without passing the gates of the validation suite
# (smoke mode only reports them); anything else is a failure, a non-finite value included.
set -euo pipefail

RUN="${RUN:-build/release/PPOKit/ppokit-run}"
PROJECT="${PROJECT:-Examples/Cloudbreak/projects/Cloudbreak}"
WORK="${WORK:-build/cloudbreak-training}"
MODE="${MODE:-train}"
SEGMENT="${SEGMENT:-1}"
MAX_MINUTES="${MAX_MINUTES:-300}"
SEGMENT_MINUTES="${SEGMENT_MINUTES:-300}"
FROM_SCRATCH="${FROM_SCRATCH:-false}"
CONFIRM_ONLY="${CONFIRM_ONLY:-false}"
STAGE="${STAGE:-}"
ENVIRONMENTS="${ENVIRONMENTS:-0}"
START_STAGE="${START_STAGE:-}"

# Updates of the smoke mode (a fresh training, then a resumed one) and its small rollout.
readonly SMOKE_UPDATES=3
readonly SMOKE_RESUMED_UPDATES=1
readonly SMOKE_ROLLOUT_STEPS=512
readonly SMOKE_MINIBATCH=256
# Exit code of ppokit-run when a suite ran and did not pass its gates.
readonly NOT_PASSED=3
# Last update of the journal before this segment trained (describe_evaluations).
segment_start_update=0

name="$(basename "$PROJECT")"
copy="$WORK/$name"
restored="$WORK/restored/$name/checkpoints"
start_weights="$WORK/start-training.ppokit"
training_log="$WORK/training.log"
evaluation_log="$WORK/evaluation.log"

fail() {
  echo "::error::$1"
  exit 1
}

# Appends its input to the job summary when there is one, and prints it.
summarize() {
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    tee -a "$GITHUB_STEP_SUMMARY"
  else
    cat
  fi
}

report_finished() {
  if [ -n "${GITHUB_OUTPUT:-}" ]; then
    echo "finished=$1" >> "$GITHUB_OUTPUT"
  fi
  echo "finished=$1"
}

check_request() {
  case "$MODE" in train|smoke) ;; *) fail "MODE is train or smoke, not '$MODE'" ;; esac
  [ -x "$RUN" ] || fail "ppokit-run is not built at $RUN"
  [ -f "$PROJECT/project.json" ] || fail "$PROJECT is not a PPOKit project"
  if [ -d "$WORK/restored" ] && [ ! -d "$restored" ]; then
    fail "the restored checkpoints are not those of $name (found: $(ls "$WORK/restored" | tr '\n' ' ')): a run resumes a run of its own project"
  fi
  if [ "$FROM_SCRATCH" = "true" ] && [ -d "$restored" ] && [ "$SEGMENT" = "1" ]; then
    fail "from_scratch starts from nothing: it cannot be combined with restored checkpoints (resume_run_id)"
  fi
  if [ -n "$START_STAGE" ] && { [ "$FROM_SCRATCH" = "true" ] || [ "$MODE" != "train" ] || [ "$CONFIRM_ONLY" = "true" ]; }; then
    fail "start_stage trains from a checkpoint's weights: not with from_scratch, smoke or confirm_only"
  fi
  if [ "$CONFIRM_ONLY" = "true" ] && [ "$MODE" = "smoke" ]; then
    fail "confirm_only replays the validation suite: it is not a smoke"
  fi
}

# Whether this segment starts at START_STAGE from a checkpoint's weights.
starts_at_stage() {
  [ -n "$START_STAGE" ] && [ "$SEGMENT" = "1" ] && [ "$MODE" = "train" ] && [ "$CONFIRM_ONLY" != "true" ]
}

# The copy of the project: the repository's files, the restored checkpoints when there are
# some, and the collection settings asked for.
prepare_copy() {
  rm -rf "$copy"
  mkdir -p "$WORK"
  cp -r "$PROJECT" "$copy"
  if [ -d "$restored" ] && [ "$MODE" = "train" ]; then
    rm -rf "$copy/checkpoints"
    mv "$restored" "$copy/checkpoints"
  fi
  rm -rf "$WORK/restored"
  if starts_at_stage; then
    # Only the weights and the optimiser carry over: the curriculum state of the checkpoint
    # belongs to the curriculum it was saved with.
    [ -f "$copy/checkpoints/latest/training.ppokit" ] || fail "start_stage needs a checkpoint to start from"
    mv "$copy/checkpoints/latest/training.ppokit" "$start_weights"
    rm -rf "$copy/checkpoints"
  fi
  local edits='.'
  if [ "$ENVIRONMENTS" -gt 0 ]; then
    edits="$edits | .ppo.environments = $ENVIRONMENTS"
  fi
  if [ "$MODE" = "smoke" ]; then
    edits="$edits | .ppo.rollout_steps = $SMOKE_ROLLOUT_STEPS | .ppo.minibatch = $SMOKE_MINIBATCH"
  fi
  jq "$edits" "$PROJECT/training.json" > "$copy/training.json"
  # A project that names a sibling project by a relative path: the copy names it by its path
  # in the repository (the pilot's game; the copilot's neural pilot).
  if [ -f "$PROJECT/config/pilot.json" ]; then
    local game
    game="$(cd "$PROJECT" && realpath "$(jq -r '.game' config/pilot.json)")"
    jq --arg game "$game" '.game = $game' "$PROJECT/config/pilot.json" > "$copy/config/pilot.json"
  fi
  local mission="config/mission_control.json"
  if [ -f "$PROJECT/$mission" ] && [ "$(jq -r '.pilot.kind' "$PROJECT/$mission")" = "neural" ]; then
    local pilot
    pilot="$(cd "$PROJECT" && realpath "$(jq -r '.pilot.project' "$mission")")"
    jq --arg pilot "$pilot" '.pilot.project = $pilot' "$PROJECT/$mission" > "$copy/$mission"
  fi
  : > "$training_log"
  : > "$evaluation_log"
}

# Runs ppokit-run train with the given options; its output goes to the training log.
train() {
  echo "ppokit-run train $*" | tee -a "$training_log"
  "$RUN" train --project "$copy" --threads auto "$@" 2>&1 | tee -a "$training_log"
}

# A value that is not a number in the training log fails the run.
check_finite() {
  if grep -E -i -q '(^|[^a-z])(nan|inf)([^a-z]|$)|non-finite' "$training_log"; then
    grep -E -i -n '(^|[^a-z])(nan|inf)([^a-z]|$)|non-finite' "$training_log" | head -5
    fail "the training printed a non-finite value"
  fi
}

# Smoke: a few updates at one stage from nothing, then a resumed training.
run_smoke() {
  local stage="$STAGE"
  if [ -z "$stage" ]; then
    stage="$(jq -r '.stages[-1].name' "$copy/curriculum.json")"
  fi
  echo "Smoke of stage $stage"
  train --fresh --curriculum-stage "$stage" --one-curriculum-stage --updates "$SMOKE_UPDATES" --save-every 1
  train --resume --updates "$SMOKE_RESUMED_UPDATES"
}

# Minutes of the run's budget left when this segment starts.
remaining_minutes() {
  echo $((MAX_MINUTES - SEGMENT_MINUTES * (SEGMENT - 1)))
}

# Training: the curriculum from where the checkpoint stands, for this segment's share of the budget.
run_training() {
  local remaining
  remaining="$(remaining_minutes)"
  [ "$remaining" -gt 0 ] || fail "segment $SEGMENT has no budget left ($MAX_MINUTES minutes in all)"
  local minutes=$((remaining < SEGMENT_MINUTES ? remaining : SEGMENT_MINUTES))
  local options=(--until-curriculum --max-seconds $((minutes * 60)))
  if [ -n "$STAGE" ]; then
    options+=(--curriculum-last-stage "$STAGE")
  fi
  if starts_at_stage; then
    "$RUN" transfer --project "$copy" --from "$start_weights" | tee -a "$training_log"
    options+=(--resume --curriculum-stage "$START_STAGE")
  elif [ "$SEGMENT" -gt 1 ]; then
    options+=(--resume)
  elif [ "$FROM_SCRATCH" = "true" ]; then
    options+=(--fresh)
  fi
  segment_start_update="$(last_update)"
  train "${options[@]}"
}

# The last update of the journal, 0 without one.
last_update() {
  local journal="$copy/checkpoints/metrics.jsonl"
  if [ -f "$journal" ]; then
    jq -s '[.[] | select(.event == "update") | .update] | max // 0' "$journal"
  else
    echo 0
  fi
}

# Whether nothing is left for a next segment: curriculum passed, or budget spent.
run_is_finished() {
  if [ "$MODE" = "smoke" ] || [ "$CONFIRM_ONLY" = "true" ]; then
    return 0
  fi
  if [ "$(jq -r '.completed' "$copy/checkpoints/curriculum-status.json")" = "true" ]; then
    return 0
  fi
  [ $(($(remaining_minutes) - SEGMENT_MINUTES)) -le 0 ]
}

# The validation suite on the LATEST at the stage reached, with its replay when there is a
# world to replay. Prints ppokit-run's exit code.
evaluate() {
  local status=0
  local replay=()
  # Only a task that declares world groups (the copilot's) can be replayed.
  if jq -e 'has("world")' "$copy/task.json" > /dev/null; then
    replay=(--replay)
  fi
  # Played at the stage reached (the last one once the curriculum is completed): the saved
  # environment state may hold a rehearsal stage instead.
  local stage=()
  local status_file="$copy/checkpoints/curriculum-status.json"
  if [ -f "$status_file" ]; then
    stage=(--curriculum-stage "$(jq -r '.stage' "$status_file")")
  fi
  "$RUN" eval --project "$copy" --suite validation --model LATEST "${stage[@]}" "${replay[@]}" > "$evaluation_log" 2>&1 || status=$?
  echo "$status"
}

describe_run() {
  local status_file="$copy/checkpoints/curriculum-status.json"
  echo "### $name $MODE, segment $SEGMENT"
  if [ -f "$status_file" ]; then
    jq -r '"Stage reached: \(.stage) (\(.index + 1)/\(.count)), update \(.updates.last), curriculum completed: \(.completed)"' \
      "$status_file"
  fi
  describe_qualification
  describe_weights
  grep -E "^Resuming|^Time budget|^The selected curriculum stage|^curriculum: Promoted" "$training_log" | tail -8 || true
  grep -E "^SHA-256|^evaluation 'validation'|^Replay of" "$evaluation_log" || true
  describe_report
  describe_channels
  describe_trend
  describe_evaluations
}

# The reward weights this segment trained with, as ppokit-run printed them when the training
# started: those of task.json, and what changed since the checkpoint was saved.
describe_weights() {
  local block
  block="$(awk '/^Reward weights/ { block = $0; inside = 1; next }
    inside && /^  / { block = block "\n" $0; next }
    { inside = 0 }
    END { if (block != "") print block }' "$training_log")"
  [ -n "$block" ] || return 0
  echo
  echo '```'
  echo "$block"
  echo '```'
  echo
}

# The last stage a reference controller reaches (qualification.json): beyond it, a gate proves
# nothing yet and nothing shows it can be passed.
describe_qualification() {
  local qualification="$copy/qualification.json"
  [ -f "$qualification" ] || return 0
  jq -r --slurpfile curriculum "$copy/curriculum.json" '.stages as $q
    | [$curriculum[0].stages[].name | select($q[.].qualified)] | last
    | "Stages qualified by a reference controller: up to \(.) (qualification.json)"' "$qualification" || true
}

# The final validation report, what a reader needs to trust it: the policy's SHA-256, the
# stage its episodes were really played at, their number, the gates and every aggregate,
# the failure causes (defeat, draw, losses_*) included.
describe_report() {
  local report="$copy/checkpoints/evaluation_validation.json"
  [ -f "$report" ] || return 0
  echo
  jq -r '"Validation of update \(.update): policy SHA-256 \(.policy_sha256), stage evaluated \((.effective_environment_state | fromjson? | .stage) // "?"), pilot \((.effective_environment_state | fromjson? | .pilot) // "n/a"), \(.episodes | length) episodes (seeds \(.seeds[0])..\(.seeds[-1])), gates passed: \(.passed)"' "$report" || true
  echo
  echo "| gate | value | threshold | passed |"
  echo "|---|---:|---:|---|"
  jq -r '.gates[] | "| \(.metric) \(.comparison) | \(.value * 1000 | round / 1000) | \(.threshold) | \(.passed) |"' "$report" || true
  echo
  echo "| aggregate | value |"
  echo "|---|---:|"
  jq -r '.aggregates | to_entries[] | "| \(.key) | \(.value // "n/a" | if type == "number" then . * 1000 | round / 1000 else . end) |"' "$report" || true
}

# Every reward channel over the last update's training rollouts (stochastic policy): mean per
# step, raw then weighted, and the mean of one episode. The validation suite reports only the
# return, not its channels.
describe_channels() {
  local journal="$copy/checkpoints/metrics.jsonl"
  [ -f "$journal" ] || return 0
  echo
  echo "| channel (training rollouts, last update) | step mean | weighted step mean | episode mean |"
  echo "|---|---:|---:|---:|"
  jq -s -r '[.[] | select(.event == "update")] | last // empty | .rewards | to_entries[]
    | "| \(.key) | \(.value.step_mean * 1e4 | round / 1e4) | \(.value.weighted_step_mean * 1e4 | round / 1e4) | \(.value.episode_mean * 1000 | round / 1000) |"' \
    "$journal" || true
}

# The training of this segment, one line every 20 updates: what PPO did (return, critic,
# step size, exploration, advantages) and what each channel paid per episode of the training
# rollouts (the stochastic policy). A stalled or unstable training shows here, without the
# journal (journal checkpoints/metrics.jsonl). Then one line per validation evaluation (the
# deterministic policy): the laps and how the leaders flew their racetracks (gates validated
# and given back by broken laps, share of the time inside the corridor, distance and height
# to the racetrack), the aircraft lost at each limit of the arena, the flights held.
describe_trend() {
  local journal="$copy/checkpoints/metrics.jsonl"
  [ -f "$journal" ] || return 0
  echo
  echo "| update | episodes | return | explained variance | value loss | KL | clip | entropy | action std | advantage (abs) | channels per episode |"
  echo "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
  jq -r --argjson from "$segment_start_update" 'def shown(precision): if . == null then "n/a" else . * precision | round / precision end;
    select(.event == "update" and .update > $from and .update % 20 == 0)
    | "| \(.update) | \(.episodes) | \(.episode_return_mean | shown(100)) | \(.ppo.explained_variance | shown(100)) | \(.ppo.value_loss | shown(1e4)) | \(.ppo.approx_kl | shown(1e4)) | \(.ppo.clip_fraction | shown(100)) | \(.ppo.entropy | shown(1000)) | \(.ppo.action_std_mean | shown(1000)) | \(.ppo.advantage_abs_mean | shown(1000)) | \([.rewards | to_entries[] | select((.value.episode_mean | fabs) > 0.005) | "\(.key) \(.value.episode_mean * 100 | round / 100)"] | join(", ")) |"' \
    "$journal" || true
  echo
  echo "| update | laps | gates validated | gates given back | in corridor | track distance (m) | track height (m) | lost at floor / ceiling / wall | flight held | length |"
  echo "|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"
  jq -r --argjson from "$segment_start_update" 'def shown(precision): if . == null then "n/a" else . * precision | round / precision end;
    select(.event == "evaluation" and .suite == "validation" and .update > $from)
    | .metrics as $m
    | "| \(.update) | \($m["laps.mean"] | shown(100)) | \($m["gates_validated.mean"] | shown(10)) | \($m["gates_forfeited.mean"] | shown(10)) | \($m["in_corridor.mean"] | shown(100)) | \($m["track_distance_m.mean"] | shown(1)) | \($m["track_height_m.mean"] | shown(1)) | \($m["losses_floor.mean"] // $m["lost_floor.rate"] | shown(100)) / \($m["losses_ceiling.mean"] // $m["lost_ceiling.rate"] | shown(100)) / \($m["losses_wall.mean"] // $m["lost_wall.rate"] | shown(100)) | \($m["flight_held.rate"] | shown(100)) | \($m.mean_length // 0 | round) |"' \
    "$journal" || true
}

# The validation evaluations of this segment's training, one line each: what the deterministic
# policy did, beyond the gates (journal checkpoints/metrics.jsonl).
describe_evaluations() {
  local journal="$copy/checkpoints/metrics.jsonl"
  [ -f "$journal" ] || return 0
  # Combat columns: the copilot only.
  jq -e -s 'any(.[]; .event == "evaluation" and (.metrics | has("victory.rate")))' "$journal" > /dev/null || return 0
  echo
  echo "| update | success | victory | draw | defeat | hits | shots | trigger | hits/shot | length |"
  echo "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
  jq -r --argjson from "$segment_start_update" 'select(.event == "evaluation" and .suite == "validation" and .update > $from)
    | .metrics as $m
    | "| \(.update) | \($m["success.rate"] // 0 | . * 100 | round)% | \($m["victory.rate"] // 0 | . * 100 | round)% | \($m["draw.rate"] // 0 | . * 100 | round)% | \($m["defeat.rate"] // 0 | . * 100 | round)% | \($m["hits_dealt.mean"] // 0 | . * 100 | round / 100) | \($m["shots.mean"] // 0 | round) | \($m["trigger_share.mean"] // 0 | . * 100 | round)% | \($m["ammunition_efficiency.mean"] // 0 | . * 1000 | round / 1000) | \($m.mean_length // 0 | round) |"' \
    "$journal" || true
  local report="$copy/checkpoints/evaluation_validation.json"
  [ -f "$report" ] || return 0
  jq -r '.aggregates as $m
    | "| end \(.update) | \($m["success.rate"] // 0 | . * 100 | round)% | \($m["victory.rate"] // 0 | . * 100 | round)% | \($m["draw.rate"] // 0 | . * 100 | round)% | \($m["defeat.rate"] // 0 | . * 100 | round)% | \($m["hits_dealt.mean"] // 0 | . * 100 | round / 100) | \($m["shots.mean"] // 0 | round) | \($m["trigger_share.mean"] // 0 | . * 100 | round)% | \($m["ammunition_efficiency.mean"] // 0 | . * 1000 | round / 1000) | \(([.episodes[].length] | add / length) | round) |"' \
    "$report" || true
}

check_request
prepare_copy

if [ -f "$copy/checkpoints/latest/policy.ppokit" ]; then
  # The starting policy loads and plays before any time is spent training.
  "$RUN" play --project "$copy" --episodes 1 --model LATEST
fi

if [ "$CONFIRM_ONLY" != "true" ]; then
  if [ "$MODE" = "smoke" ]; then
    run_smoke
  else
    run_training
  fi
  check_finite
fi

finished=false
if run_is_finished; then
  finished=true
fi
evaluation="$(evaluate)"
describe_run | summarize
report_finished "$finished"

if [ "$evaluation" -ne 0 ] && [ "$evaluation" -ne "$NOT_PASSED" ]; then
  cat "$evaluation_log"
  fail "the validation suite could not be played (exit $evaluation)"
fi
if [ "$evaluation" -eq "$NOT_PASSED" ]; then
  if [ "$MODE" = "smoke" ] || [ "$finished" = "false" ]; then
    echo "::warning::the validation gates are not met yet"
  else
    echo "::error::the validation gates are not met at the end of this run (to train further: resume_run_id)"
    exit "$NOT_PASSED"
  fi
fi
