#!/usr/bin/env bash
# One resumable segment of a Cloudbreak training run, for the CI workflow
# (.github/workflows/cloudbreak-training.yml) and, with the same result, for a Linux shell.
#
# It works on a copy of the repository's project, so the versioned weights are never touched.
# ppokit-run does all the work with its existing options: the native engine chains the stages
# of curriculum.json; this script only prepares the copy, bounds the time and reads the verdict.
#
# Environment variables (all optional but RUN):
#   RUN               ppokit-run (default: the one built from the PPOStudio sources,
#                     build/release/_deps/ppostudio_source-build/ppokit-run, else the binary
#                     package's, build/release/_deps/ppostudio-src/bin/ppokit-run)
#   PROJECT           project to copy (default: Examples/Cloudbreak/projects/Cloudbreak, the
#                     copilot; Examples/Cloudbreak/projects/CloudbreakPilot is the pilot)
#   WORK              working folder (default: build/cloudbreak-training); the copy is
#                     WORK/<name of the project's folder>
#   MODE              train (default) or smoke
#   SEGMENT           1 for the first segment of a run (default), 2, 3... for the next ones
#   MAX_MINUTES       training budget of the whole run, in minutes (default 300)
#   SEGMENT_MINUTES   budget of one segment, in minutes (default 300)
#   FROM_SCRATCH      true: the first segment ignores the copy's checkpoint (--fresh)
#   CONFIRM_ONLY      true: no training, validate the suite and any intact-patrol criterion; the final
#                     suite (100 seeds) qualifies the LATEST and the BEST at every stage passed
#   STAGE             train: last stage of the curriculum to pass (empty: all of it);
#                     smoke: the stage to exercise (empty: the last one of curriculum.json)
#   ENVIRONMENTS      environments of the collection (empty or 0: those of training.json)
#   START_STAGE       train, first segment: start at this stage of curriculum.json from the
#                     START_MODEL checkpoint (restored, else the repository's), even when
#                     curriculum.json changed since it was saved (ppokit-run transfer). A normal
#                     resume without START_STAGE continues the LATEST and requires the same
#                     curriculum plan. The stages protected by the retention rule stay protected.
#   START_MODEL       BEST (default) or LATEST: the checkpoint START_STAGE starts from
#   CURRICULUM        complet (default): the whole curriculum.json, up to STAGE when set;
#                     strategique: the copilot's strategic curriculum, 1v0 to 6v6-consolidation
#                     (train or confirm_only). Its first segment without restored checkpoints
#                     starts a new copilot (as from_scratch): the repository's one is not resumed.
#   THRESHOLD         promotion threshold for success and intact patrols, in percent (1 to 100;
#                     empty: those of curriculum.json). Part of the plan: a resumed run keeps it.
#
# Checkpoints of an earlier segment or run are taken from WORK/restored/<name>/checkpoints
# when that folder exists (an unpacked artifact); they replace the copy's.
#
# A project with eval/rappel.json (the copilot, the pilot) ends each train or confirm_only
# segment with its recalls: the rappel suite (independent seeds) played by the LATEST and the
# BEST, reports in checkpoints/rappel/; the copilot at 1v0 to 6v0 and at every combat stage
# passed, the pilot (a curriculum without missions) at every stage passed. Retention rule: a
# stage the curriculum has promoted becomes protected the first time the LATEST reaches 24 of
# the 26 recall episodes at it (checkpoints/rappel/protected.json, kept across segments and
# resumed runs); before that, and for a stage still to be learned, its recalls are only shown.
# A protected stage that falls to 23 or fewer is played again on the 100 seeds of the
# confirmation suite, and the run stops (exit 4) only when it no longer passes its promotion
# threshold there: THRESHOLD when set, else the success.rate gate of the project's validation
# suite (the pilot: 92 %), else 75 %. A stage passed but never protected (its LATEST has not yet
# reached 24/26) is listed as such: its fall does not stop the run.
# Once the strategic curriculum is completed, the copilot's final suite (100 seeds never used
# to promote) is played by the LATEST and the BEST at every patrol stage and every combat
# stage passed.
#
# Output: WORK/<name>/checkpoints (LATEST, BEST, reports, journal, stage reached, replay),
# WORK/training.log and WORK/evaluation.log; `finished=true|false` in $GITHUB_OUTPUT when set
# (false: budget and stages remain, a next segment should resume).
# Exit code: 0; 3 when the run ends without passing the gates of the validation suite
# (smoke mode only reports them); 4 when the retention rule stops the run; anything else is a
# failure, a non-finite value included.
set -euo pipefail

if [ -z "${RUN:-}" ]; then
  RUN=build/release/_deps/ppostudio_source-build/ppokit-run
  [ -x "$RUN" ] || RUN=build/release/_deps/ppostudio-src/bin/ppokit-run
fi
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
START_MODEL="${START_MODEL:-BEST}"
CURRICULUM="${CURRICULUM:-complet}"
THRESHOLD="${THRESHOLD:-}"

# Updates of the smoke mode (a fresh training, then a resumed one) and its small rollout.
readonly SMOKE_UPDATES=3
readonly SMOKE_RESUMED_UPDATES=1
readonly SMOKE_ROLLOUT_STEPS=512
readonly SMOKE_MINIBATCH=256
# Exit code of ppokit-run when a suite ran and did not pass its gates.
readonly NOT_PASSED=3
# Exit code of a run stopped by the retention rule of the recalls.
readonly RETENTION_STOP=4
# The strategic curriculum: its last stage, and the patrol stages recalled at every segment.
readonly STRATEGIC_LAST_STAGE=6v6-consolidation
readonly PATROL_STAGES=(1v0 2v0 3v0 4v0 5v0 6v0)
# Retention rule: successes of the 26 recall episodes that protect a stage. The successes of
# the 100 confirmation episodes under which a protected stage that fell stops the run are the
# promotion threshold (confirmation_threshold): a skill is lost when it would no longer pass
# its own gate.
readonly RETENTION_KEEP=24
# Set by run_recalls when the retention rule stops the run.
retention_stopped=false
# Last update of the journal before this segment trained (describe_evaluations).
segment_start_update=0

name="$(basename "$PROJECT")"
copy="$WORK/$name"
restored="$WORK/restored/$name/checkpoints"
start_training="$WORK/start-training.ppokit"
start_protected="$WORK/start-protected.json"
training_log="$WORK/training.log"
evaluation_log="$WORK/evaluation.log"

fail() {
  echo "::error::$1" >&2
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
  case "$START_MODEL" in BEST|LATEST) ;; *) fail "START_MODEL is BEST or LATEST, not '$START_MODEL'" ;; esac
  if [ "$START_MODEL" != "BEST" ] && [ -z "$START_STAGE" ]; then
    fail "start_model chooses the checkpoint of start_stage: it needs start_stage"
  fi
  if [ "$CONFIRM_ONLY" = "true" ] && [ "$MODE" = "smoke" ]; then
    fail "confirm_only replays the validation suite: it is not a smoke"
  fi
  case "$CURRICULUM" in complet|strategique) ;; *) fail "CURRICULUM is complet or strategique, not '$CURRICULUM'" ;; esac
  if [ -n "$THRESHOLD" ] && { ! [[ "$THRESHOLD" =~ ^[0-9]+$ ]] || [ "$THRESHOLD" -lt 1 ] || [ "$THRESHOLD" -gt 100 ]; }; then
    fail "THRESHOLD is a whole percentage from 1 to 100, not '$THRESHOLD'"
  fi
  if [ "$CURRICULUM" = "strategique" ]; then
    gives_missions "$PROJECT/curriculum.json" || fail "the strategic curriculum is the copilot's (Cloudbreak), not $name's"
    [ "$MODE" = "train" ] || fail "the strategic curriculum trains (mode train, or confirm_only): not a smoke"
    if [ -n "$STAGE" ] && [ "$STAGE" != "$STRATEGIC_LAST_STAGE" ]; then
      fail "the strategic curriculum ends at $STRATEGIC_LAST_STAGE: stage '$STAGE' is refused"
    fi
    STAGE="$STRATEGIC_LAST_STAGE"
    # A new copilot meets patrol and combat early: the repository's one, trained on patrol
    # alone, is kept as a reference and is not resumed.
    if [ "$SEGMENT" = "1" ] && [ ! -d "$restored" ] && [ -z "$START_STAGE" ] && [ "$CONFIRM_ONLY" != "true" ]; then
      FROM_SCRATCH=true
    fi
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
  if [ "$FROM_SCRATCH" = "true" ] && [ "$SEGMENT" = "1" ] && [ "$MODE" = "train" ]; then
    # A new model owes nothing to the repository's checkpoints: neither weights nor BEST.
    rm -rf "$copy/checkpoints"
  fi
  if starts_at_stage; then
    # The BEST is the most capable known copilot by default, while LATEST is the exact
    # continuation point (START_MODEL=LATEST when the BEST no longer holds what the LATEST
    # holds). Transfer its network and optimiser, but not the state of the former curriculum.
    local start_dir
    start_dir="$(echo "$START_MODEL" | tr '[:upper:]' '[:lower:]')"
    [ -f "$copy/checkpoints/$start_dir/training.ppokit" ] || fail "start_stage needs a $START_MODEL training checkpoint to start from"
    # Preserve the selected actor separately for a direct self-play transfer. The
    # learner publishes a different LATEST before its very first validation.
    local initial="$WORK/initial-opponent.ppokit"
    rm -f "$initial"
    if jq -e --arg stage "$START_STAGE" 'any(.stages[]; .name == $stage and .payload.opponent == "frozen")' "$copy/curriculum.json" > /dev/null; then
      cp "$copy/checkpoints/$start_dir/policy.ppokit" "$initial"
    fi
    mv "$copy/checkpoints/$start_dir/training.ppokit" "$start_training"
    # What the retention rule protects is a fact about the network, not about the former
    # curriculum: it goes with the transferred weights.
    rm -f "$start_protected"
    if [ -f "$copy/checkpoints/rappel/protected.json" ]; then
      mv "$copy/checkpoints/rappel/protected.json" "$start_protected"
    fi
    rm -rf "$copy/checkpoints"
    if [ -f "$initial" ]; then
      mkdir -p "$copy/checkpoints/initial_opponent"
      mv "$initial" "$copy/checkpoints/initial_opponent/policy.ppokit"
    fi
    if [ -f "$start_protected" ]; then
      mkdir -p "$copy/checkpoints/rappel"
      mv "$start_protected" "$copy/checkpoints/rappel/protected.json"
      echo "Kept the stages protected by the retention rule: $(jq -r 'keys | join(", ")' "$copy/checkpoints/rappel/protected.json")."
    fi
  fi
  local edits='.'
  if [ "$ENVIRONMENTS" -gt 0 ]; then
    edits="$edits | .ppo.environments = $ENVIRONMENTS"
  fi
  if [ "$MODE" = "smoke" ]; then
    edits="$edits | .ppo.rollout_steps = $SMOKE_ROLLOUT_STEPS | .ppo.minibatch = $SMOKE_MINIBATCH"
  fi
  jq "$edits" "$PROJECT/training.json" > "$copy/training.json"
  # One threshold for success and intact patrols, as BlueDefense's threshold_percent; the
  # other promotions (a self-play generation, an update budget) keep theirs.
  if [ -n "$THRESHOLD" ]; then
    jq --argjson threshold "$THRESHOLD" '.stages |= map(if .promotion.source == "evaluation" and (.promotion.metric == "success.rate" or .promotion.metric == "patrol_intact.rate")
      then .promotion.threshold = ($threshold / 100) else . end)' "$PROJECT/curriculum.json" > "$copy/curriculum.json"
  fi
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
    "$RUN" transfer --project "$copy" --from "$start_training" | tee -a "$training_log"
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

# Outside self-play the validation suite's duel gates pass unconditionally.
# Use the evaluated stage's own patrol threshold, including any run override.
patrol_criterion() {
  local report="$copy/checkpoints/evaluation_validation.json"
  [ -f "$report" ] || return 0
  jq -c --slurpfile plan "$copy/curriculum.json" '
    (.effective_environment_state | fromjson? | .stage) as $stage |
    .aggregates as $metrics |
    $plan[0].stages[] | select(.name == $stage and .promotion.metric == "patrol_intact.rate") |
    .promotion as $p | $metrics[$p.metric] as $value |
    {stage: $stage, value: $value, threshold: $p.threshold,
     met: (($value | type) == "number" and $value >= $p.threshold)}' "$report"
}

# A failed confirmation rejects the checkpoint. During training the curriculum
# itself holds the stage until it passes, without interrupting collection.
check_patrol_confirmation() {
  if [ "$CONFIRM_ONLY" = "true" ] && [ -n "$patrol_result" ] && ! jq -e '.met' <<< "$patrol_result" > /dev/null; then
    echo "::error::the LATEST did not confirm the intact-patrol criterion at the evaluated stage"
    return "$NOT_PASSED"
  fi
}

describe_run() {
  local status_file="$copy/checkpoints/curriculum-status.json"
  echo "### $name $MODE, segment $SEGMENT (curriculum $CURRICULUM${THRESHOLD:+, threshold $THRESHOLD %})"
  if [ -f "$status_file" ]; then
    jq -r '"Stage reached: \(.stage) (\(.index + 1)/\(.count)), update \(.updates.last), curriculum completed: \(.completed)"' \
      "$status_file"
    if [ "$finished" = "true" ] && [ "$MODE" = "train" ] && [ "$CONFIRM_ONLY" != "true" ] \
      && [ "$(jq -r '.completed' "$status_file")" != "true" ]; then
      echo
      echo "**Budget spent before the curriculum was completed: this is not a convergence.** To train further: resume_run_id."
    fi
  fi
  describe_qualification
  grep -E "^Resuming|^Time budget|^The selected curriculum stage|^curriculum: Promoted" "$training_log" | tail -8 || true
  grep -E "^SHA-256|^evaluation 'validation'|^Replay of" "$evaluation_log" || true
  describe_report
  describe_channels
  describe_training_stages
  describe_trend
  describe_evaluations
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
  if [ -n "$patrol_result" ]; then
    jq -r '"Patrol criterion at \(.stage): patrol_intact.rate = \(.value // "unavailable"), required >= \(.threshold), met: \(.met)."' <<< "$patrol_result"
  fi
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

# The active rehearsal can differ from the stage being evaluated. Count every
# update in this segment, including blocks shorter than the trend sampling period.
describe_training_stages() {
  local journal="$copy/checkpoints/metrics.jsonl"
  [ -f "$journal" ] || return 0
  jq -sr --argjson from "$segment_start_update" '
    [.[] | select(.event == "update" and .update > $from and .rewards.FormationKeeping != null)]
    | select(length > 0) | group_by(.stage)
    | "", "| stage trained | updates | updates with nonzero FormationKeeping |", "|---|---:|---:|",
      (.[] | "| \(.[0].stage // "n/a") | \(length) | \(map(select(.rewards.FormationKeeping.active_share > 0)) | length) |")' "$journal"
}

# The training of this segment, one line every 20 updates: what PPO did (return, critic,
# step size, exploration) and what each channel paid per episode. A stalled or unstable
# training shows here, without the journal (journal checkpoints/metrics.jsonl).
describe_trend() {
  local journal="$copy/checkpoints/metrics.jsonl"
  [ -f "$journal" ] || return 0
  echo
  echo "| update | episodes | return | explained variance | KL | clip | action std | channels per episode |"
  echo "|---:|---:|---:|---:|---:|---:|---:|---|"
  jq -r --argjson from "$segment_start_update" 'select(.event == "update" and .update > $from and .update % 20 == 0)
    | "| \(.update) | \(.episodes) | \(.episode_return_mean * 100 | round / 100) | \(.ppo.explained_variance * 100 | round / 100) | \(.ppo.approx_kl * 1e4 | round / 1e4) | \(.ppo.clip_fraction * 100 | round / 100) | \(.ppo.action_std_mean // 0 | . * 1000 | round / 1000) | \([.rewards | to_entries[] | select((.value.episode_mean | fabs) > 0.005) | "\(.key) \(.value.episode_mean * 100 | round / 100)"] | join(", ")) |"' \
    "$journal" || true
  echo
  echo "| update | patrol completed intact | laps | lost at the arena limits | flight held | length |"
  echo "|---:|---:|---:|---:|---:|---:|"
  jq -r --argjson from "$segment_start_update" 'select(.event == "evaluation" and .suite == "validation" and .update > $from)
    | .metrics as $m
    | "| \(.update) | \($m["patrol_intact.rate"] // "n/a") | \($m["laps.mean"] // "n/a") | \($m["losses_boundary.mean"] // $m["lost_floor.rate"] // "n/a") | \($m["flight_held.rate"] // "n/a") | \($m.mean_length // 0 | round) |"' \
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
  echo "| update | success | victory | draw | defeat | hits | missiles | missile hits | length |"
  echo "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
  jq -r --argjson from "$segment_start_update" 'select(.event == "evaluation" and .suite == "validation" and .update > $from)
    | .metrics as $m
    | "| \(.update) | \($m["success.rate"] // 0 | . * 100 | round)% | \($m["victory.rate"] // 0 | . * 100 | round)% | \($m["draw.rate"] // 0 | . * 100 | round)% | \($m["defeat.rate"] // 0 | . * 100 | round)% | \($m["hits_dealt.mean"] // 0 | . * 100 | round / 100) | \($m["missiles.mean"] // 0 | . * 100 | round / 100) | \($m["missile_hits.mean"] // 0 | . * 100 | round / 100) | \($m.mean_length // 0 | round) |"' \
    "$journal" || true
  local report="$copy/checkpoints/evaluation_validation.json"
  [ -f "$report" ] || return 0
  jq -r '.aggregates as $m
    | "| end \(.update) | \($m["success.rate"] // 0 | . * 100 | round)% | \($m["victory.rate"] // 0 | . * 100 | round)% | \($m["draw.rate"] // 0 | . * 100 | round)% | \($m["defeat.rate"] // 0 | . * 100 | round)% | \($m["hits_dealt.mean"] // 0 | . * 100 | round / 100) | \($m["missiles.mean"] // 0 | . * 100 | round / 100) | \($m["missile_hits.mean"] // 0 | . * 100 | round / 100) | \(([.episodes[].length] | add / length) | round) |"' \
    "$report" || true
}

# SHA-256 of a model's policy, empty without one.
policy_sha() {
  local file="$copy/checkpoints/$1/policy.ppokit"
  [ -f "$file" ] || return 0
  sha256sum "$file" | cut -d' ' -f1
}

# Plays a suite with a model at a stage; keeps its report as checkpoints/rappel/<model>-<suite>-<stage>.json.
recall() {
  local suite="$1" model="$2" stage="$3"
  local kept="$copy/checkpoints/rappel/$model-$suite-$stage.json"
  mkdir -p "$copy/checkpoints/rappel"
  # --model BEST names the BEST of the suite played, and these suites keep none: the BEST of
  # the validation suite is played as a policy file, the one its manifest names.
  local policy=(--model "$model")
  if [ "$model" = "BEST" ]; then
    policy=(--policy "checkpoints/best/$(jq -r '.policy' "$copy/checkpoints/best/validation.json")")
  fi
  "$RUN" eval --project "$copy" --suite "$suite" "${policy[@]}" --curriculum-stage "$stage" >> "$evaluation_log" 2>&1 \
    || fail "the $suite suite could not be played by the $model at $stage (evaluation.log)"
  mv "$copy/checkpoints/evaluation_$suite.json" "$kept"
  echo "$kept"
}

# Recall the skill required by the curriculum. The pilot and consolidation stages
# retain their previous success measure. Missing patrol metrics must fail visibly.
recall_metric() {
  jq -er --arg stage "$1" '.stages[] | select(.name == $stage)
    | if .promotion.metric == "patrol_intact.rate" then .promotion.metric else "success.rate" end' "$copy/curriculum.json"
}

# Formation columns apply only to patrols with live wingmen.
recall_header() {
  echo "| stage | model | suite | criterion | passed | success | flight intact | laps | boundary losses | below floor | collisions | slot km | near slot | descent requested when low | policy SHA-256 |"
  echo "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
}

# One line of the recall table from a kept report.
recall_row() {
  local report="$1" model="$2" stage="$3" suite="$4" metric
  metric="$(recall_metric "$stage")"
  jq -er --arg model "$model" --arg stage "$stage" --arg suite "$suite" --arg metric "$metric" '
    def percent: if type == "number" then ((. * 100 | round | tostring) + "%") else "n/a" end;
    def rounded: if type == "number" then . * 100 | round / 100 else "n/a" end;
    .aggregates as $m | (.episodes | length) as $n |
    [$stage, $model, $suite, $metric, "\($m[$metric] * $n | round)/\($n)",
     ($m["success.rate"] | percent), ($m["flight_held.rate"] | percent), ($m["laps.mean"] | rounded),
     ($m["losses_boundary.mean"] | rounded), ($m["boundary_floor.mean"] | rounded),
     ($m["losses_collision.mean"] | rounded),
     ($m["wingman_distance_m.mean"] | if type == "number" then . / 1000 | rounded else "n/a" end),
     ($m["wingman_near_slot.mean"] | if type == "number" then (. * 100 | rounded | tostring) + "%" else "n/a" end),
     (if $m["wingman_low_below_slot.mean"] > 0 and $m["wingman_descent_requested.mean"] != null
      then $m["wingman_descent_requested.mean"] / $m["wingman_low_below_slot.mean"] | percent else "n/a" end),
     .policy_sha256[0:12]] | "| " + join(" | ") + " |"' "$report"
}

recall_successes() {
  local metric
  metric="$(recall_metric "$2")"
  jq -er --arg metric "$metric" '.aggregates[$metric] * (.episodes | length) | round' "$1"
}

# The scripted combat stages passed. A self-play score against a moving incumbent
# must never enter the fixed-scenario retention threshold.
passed_combat_stages() {
  local status_file="$copy/checkpoints/curriculum-status.json"
  [ -f "$status_file" ] || return 0
  jq -r --slurpfile status "$status_file" '.stages as $stages
    | ([$stages[].name] | index($status[0].stage)) as $reached
    | $stages[0:$reached][] | select(.payload.mission == "combat" and .payload.opponent != "frozen") | .name' "$copy/curriculum.json"
}

# Every stage passed: those before the stage reached.
passed_stages() {
  local status_file="$copy/checkpoints/curriculum-status.json"
  [ -f "$status_file" ] || return 0
  jq -r --slurpfile status "$status_file" '.stages as $stages
    | ([$stages[].name] | index($status[0].stage)) as $reached
    | $stages[0:$reached][] | .name' "$copy/curriculum.json"
}

# Whether a curriculum gives missions: the copilot's does, the pilot's gives flight goals.
gives_missions() {
  jq -e 'any(.stages[]; .payload.mission != null)' "$1" > /dev/null
}

# Once the four-aircraft confirmation has passed it supersedes the introductory
# patrol on the same layout. Its protection must be earned on the stricter criterion.
patrol_stages() {
  local stage
  for stage in "${PATROL_STAGES[@]}"; do
    if [ "$stage" = "4v0" ] && stage_passed "4v0-confirmation"; then
      echo "4v0-confirmation"
    else
      echo "$stage"
    fi
  done
}

# The stages the recalls play: for the copilot (a curriculum of missions) its patrol stages
# and the combat stages it passed, for the pilot every stage it passed.
recalled_stages() {
  if gives_missions "$copy/curriculum.json"; then
    patrol_stages
    passed_combat_stages
  else
    passed_stages
  fi
}

# Successes of the 100 confirmation episodes under which a protected stage is lost: THRESHOLD
# when set, else the success.rate gate of the validation suite (">= 0.92": 92), else 75.
confirmation_threshold() {
  if [ -n "$THRESHOLD" ]; then
    echo "$THRESHOLD"
    return
  fi
  jq -r '.gates["success.rate"] // ">= 0.75" | sub("^>= *"; "") | tonumber * 100 | round' "$copy/eval/validation.json"
}

# Whether the curriculum has promoted a stage: it stands before the stage reached.
stage_passed() {
  local status_file="$copy/checkpoints/curriculum-status.json"
  [ -f "$status_file" ] || return 1
  jq -e --arg stage "$1" --slurpfile status "$status_file" '[.stages[].name] as $names
    | ($names | index($stage)) as $i | $i != null and $i < ($names | index($status[0].stage))' "$copy/curriculum.json" > /dev/null
}

# Whether a stage is protected by the retention rule (checkpoints/rappel/protected.json): a
# stage the curriculum has promoted. One still to be learned, or being learned, is only shown,
# however well it was played before its turn.
is_protected() {
  local file="$copy/checkpoints/rappel/protected.json"
  stage_passed "$1" && [ -f "$file" ] && jq -e --arg stage "$1" --arg metric "$(recall_metric "$1")" \
    'has($stage) and ((.[$stage].metric // "success.rate") == $metric)' "$file" > /dev/null
}

# Protects a stage: the update and the recall successes that qualified it are kept.
protect() {
  local stage="$1" successes="$2"
  local file="$copy/checkpoints/rappel/protected.json"
  [ -f "$file" ] || echo '{}' > "$file"
  local kept
  kept="$(jq --arg stage "$stage" --argjson successes "$successes" --argjson update "$(last_update)" \
    --arg metric "$(recall_metric "$stage")" '.[$stage] = {update: $update, successes: $successes, metric: $metric}' "$file")"
  echo "$kept" > "$file"
}

# Recalls at the end of a segment, the retention rule, and the final suite once the
# strategic curriculum is completed. Sets retention_stopped.
run_recalls() {
  [ -f "$copy/eval/rappel.json" ] && [ "$MODE" = "train" ] || return 0
  [ -f "$copy/checkpoints/latest/policy.ppokit" ] || return 0
  local models=(LATEST)
  local latest_sha best_sha
  latest_sha="$(policy_sha latest)"
  best_sha="$(policy_sha best)"
  if [ -n "$best_sha" ] && [ "$best_sha" != "$latest_sha" ]; then
    models+=(BEST)
  fi
  local listed confirmed
  listed="$(recalled_stages)" || fail "the stages to recall could not be listed (curriculum-status.json)"
  confirmed="$(confirmation_threshold)" || fail "the confirmation threshold could not be read (eval/validation.json)"
  local stages=()
  [ -z "$listed" ] || mapfile -t stages <<< "$listed"
  echo
  echo "#### Recalls (suite rappel, seeds 940001.., independent of the promotions)"
  echo
  recall_header
  local model stage report successes
  local fallen=() newly=() best_fallen=() stopped=() unprotected=()
  for model in "${models[@]}"; do
    for stage in "${stages[@]}"; do
      report="$(recall rappel "$model" "$stage")"
      recall_row "$report" "$model" "$stage" rappel
      successes="$(recall_successes "$report" "$stage")"
      if [ "$model" = "BEST" ]; then
        if is_protected "$stage" && [ "$successes" -lt "$RETENTION_KEEP" ]; then
          best_fallen+=("$stage ($successes/26)")
        fi
      elif [ "$successes" -ge "$RETENTION_KEEP" ]; then
        if stage_passed "$stage" && ! is_protected "$stage"; then
          protect "$stage" "$successes"
          newly+=("$stage")
        fi
      elif is_protected "$stage"; then
        fallen+=("$stage")
      elif stage_passed "$stage"; then
        unprotected+=("$stage ($successes/26)")
      fi
    done
  done
  # A fall seen on 26 seeds is decided on the 100 seeds of the confirmation suite.
  for stage in "${fallen[@]}"; do
    report="$(recall confirmation LATEST "$stage")"
    recall_row "$report" LATEST "$stage" confirmation
    successes="$(recall_successes "$report" "$stage")"
    if [ "$successes" -lt "$confirmed" ]; then
      stopped+=("$stage ($successes/100)")
    fi
  done
  echo
  echo "Protected stages (24/26 reached once by the LATEST): $(jq -r 'keys | if length == 0 then "none yet" else join(", ") end' "$copy/checkpoints/rappel/protected.json" 2> /dev/null || echo "none yet")$([ "${#newly[@]}" -gt 0 ] && echo "; new in this segment: ${newly[*]}")."
  if [ "${#unprotected[@]}" -gt 0 ]; then
    echo "Passed but not protected (never 24/26 by the LATEST, their fall does not stop the run): ${unprotected[*]}."
  fi
  if [ "${#models[@]}" -eq 1 ] && [ -n "$best_sha" ]; then
    echo "The BEST is the LATEST (same policy)."
  elif [ -n "$best_sha" ]; then
    echo "BEST: $([ "${#best_fallen[@]}" -eq 0 ] && echo "it holds every protected stage (24/26 or more)" || echo "**it does not hold ${best_fallen[*]}: not to be versioned as it is**")."
  fi
  if [ "${#fallen[@]}" -gt 0 ] && [ "${#stopped[@]}" -eq 0 ]; then
    echo "::warning::protected recall under 24/26 for the LATEST at ${fallen[*]}: not confirmed on 100 seeds ($confirmed or more succeed), the run goes on"
  fi
  if [ "${#stopped[@]}" -gt 0 ]; then
    retention_stopped=true
    echo "**Retention rule: the LATEST lost ${stopped[*]}, confirmed on 100 seeds. The run stops here, to be analysed (nothing is corrected automatically).**"
  fi
  run_final
}

# The final suite of a project that has one (eval/final.json: the copilot), once the strategic
# curriculum is completed, and for any confirm_only run
# (the qualification of a checkpoint before it is versioned): the LATEST and the BEST (when
# it is another policy) at every patrol stage and every combat stage passed.
run_final() {
  [ -f "$copy/eval/final.json" ] || return 0
  if [ "$CONFIRM_ONLY" != "true" ]; then
    [ "$CURRICULUM" = "strategique" ] || return 0
    local status_file="$copy/checkpoints/curriculum-status.json"
    [ -f "$status_file" ] && [ "$(jq -r '.completed' "$status_file")" = "true" ] || return 0
  fi
  local models=(LATEST)
  local latest_sha best_sha
  latest_sha="$(policy_sha latest)"
  best_sha="$(policy_sha best)"
  if [ -n "$best_sha" ] && [ "$best_sha" != "$latest_sha" ]; then
    models+=(BEST)
  fi
  local stages=()
  mapfile -t stages < <(patrol_stages)
  mapfile -t -O "${#stages[@]}" stages < <(passed_combat_stages)
  echo
  echo "#### Final qualification (suite final, 100 seeds 950001.. never used to promote), ${models[*]}, every stage"
  echo
  recall_header
  local model stage report
  for model in "${models[@]}"; do
    for stage in "${stages[@]}"; do
      report="$(recall final "$model" "$stage")"
      recall_row "$report" "$model" "$stage" final
    done
  done
}

# Allow the regression test to exercise the report checks without running a job.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then return 0; fi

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
patrol_result="$(patrol_criterion)"
describe_run | summarize
# Recalls write to the summary; the retention rule may end the chain of segments.
recalls="$WORK/recalls.md"
run_recalls > "$recalls"
summarize < "$recalls"
if [ "$retention_stopped" = "true" ]; then
  finished=true
fi
report_finished "$finished"
if [ "$retention_stopped" = "true" ]; then
  echo "::error::the retention rule stopped the run: a protected stage of the LATEST fell and the 100 confirmation seeds confirm it (see the recalls)"
  exit "$RETENTION_STOP"
fi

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
check_patrol_confirmation
