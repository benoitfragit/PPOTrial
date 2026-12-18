#!/usr/bin/env bash
# Evaluate one candidate against each archived policy, without touching any checkpoint.
# Usage: bash tools/cloudbreak/compare_selfplay.sh sp-6v6 NEW.ppokit OLD.ppokit [OTHER.ppokit ...]
# RUN and PROJECT have the same meaning as in train_segment.sh. REPORTS must be a new directory.
set -euo pipefail

if (( $# < 3 )); then
  echo "Expected a self-play stage, a candidate and one or more opponent policy files" >&2
  exit 2
fi
stage="$1"
candidate="$2"
shift 2
project="${PROJECT:-Examples/Cloudbreak/projects/Cloudbreak}"
run="${RUN:-build/release/_deps/ppostudio_source-build/ppokit-run}"
if [[ -z "${RUN:-}" && ! -x "$run" ]]; then
  run=build/release/_deps/ppostudio-src/bin/ppokit-run
fi
reports="${REPORTS:-build/cloudbreak-comparison}"
jq -e --arg stage "$stage" 'any(.stages[]; .name == $stage and .payload.opponent == "frozen")' \
  "$project/curriculum.json" > /dev/null || { echo "Not a frozen stage: $stage" >&2; exit 2; }
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
# Copy the installed project without a BEST. The opponent is the only LATEST.
game="$scratch/game"
mkdir -p "$game/checkpoints/latest"
for item in "$project"/*; do
  if [[ "$(basename "$item")" != checkpoints ]]; then
    cp -R "$item" "$game/"
  fi
done
mission=config/mission_control.json
if jq -e '.pilot.kind == "neural"' "$project/$mission" > /dev/null; then
  pilot="$(cd "$project" && realpath "$(jq -r '.pilot.project' "$mission")")"
  jq --arg pilot "$pilot" '.pilot.project = $pilot' "$project/$mission" > "$game/$mission"
fi
# Use the promotion thresholds verbatim, but never the selection seeds or the BEST writer.
jq --slurpfile validation "$game/eval/validation.json" \
  '.gates = $validation[0].gates | del(.best, .during_training)' \
  "$project/eval/confirmation.json" > "$game/eval/confirmation.json"
cp "$candidate" "$game/candidate.ppokit"
digest() { sha256sum < "$1" | cut -d' ' -f1; }
actor="$(digest "$game/candidate.ppokit")"
mkdir -p "$(dirname "$reports")"
mkdir "$reports"
printf 'candidate\topponent\tstage\tduel\tp\tscripted\tconfirmed\n' > "$reports/results.tsv"
verdict=0
for policy in "$@"; do
  cp "$policy" "$game/checkpoints/latest/policy.ppokit"
  rival="$(digest "$game/checkpoints/latest/policy.ppokit")"
  if [[ "$rival" == "$actor" || -e "$reports/$rival.json" ]]; then
    echo "Identical or duplicate policy: $policy" >&2
    exit 2
  fi
  status=0
  "$run" eval --project "$game" --policy candidate.ppokit --suite confirmation \
    --curriculum-stage "$stage" > "$reports/$rival.log" 2>&1 || status=$?
  if (( status != 0 && status != 3 )); then
    cat "$reports/$rival.log" >&2
    exit 1
  fi
  report="$game/checkpoints/evaluation_confirmation.json"
  jq -e --arg actor "$actor" --arg rival "$rival" --arg stage "$stage" '
    (.effective_environment_state | fromjson) as $env |
    .policy_sha256 == $actor and $env.opponent.sha256 == $rival and $env.stage == $stage
    and .environment_scope == "campaign" and (.aggregates["duel.mean"] | type == "number")
    and (.aggregates["duel_p.mean"] | type == "number")' "$report" > /dev/null
  mv "$report" "$reports/$rival.json"
  jq -r --arg actor "$actor" --arg rival "$rival" --arg stage "$stage" '
    .aggregates as $a |
    [$actor, $rival, $stage, $a["duel.mean"], $a["duel_p.mean"], $a["scripted_success.mean"], .passed] | @tsv' \
    "$reports/$rival.json" | tee -a "$reports/results.tsv"
  if (( status == 3 )); then
    verdict=3
  fi
done
exit "$verdict"
