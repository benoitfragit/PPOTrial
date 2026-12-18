#!/usr/bin/env bash
# A passing duel suite cannot certify a patrol with missing wingmen.
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
PROJECT="$root/Examples/Cloudbreak/projects/Cloudbreak"
source "$root/tools/cloudbreak/train_segment.sh"
mkdir -p "$copy/checkpoints"
# Use a run override, not the repository's default threshold.
jq '(.stages[] | select(.name == "6v0").promotion.threshold) = 0.8' "$PROJECT/curriculum.json" > "$copy/curriculum.json"

check_report() {
  local stage="$1" rate="$2" expected="$3" status=0
  jq -n --arg stage "$stage" --argjson rate "$rate" '
    {passed:true, effective_environment_state:({stage:$stage}|tojson),
     aggregates:({"success.rate":1} + (if $rate == null then {} else {"patrol_intact.rate":$rate} end))}' \
    > "$copy/checkpoints/evaluation_validation.json"
  patrol_result="$(patrol_criterion)"
  check_patrol_confirmation > "$WORK/verdict" || status=$?
  if [ "$status" -ne "$expected" ]; then
    echo "$stage rate=$rate confirm_only=$CONFIRM_ONLY expected $expected, got $status" >&2
    exit 1
  fi
}

CONFIRM_ONLY=true
check_report 6v0 0.75 3
check_report 6v0 null 3
check_report 6v0 0.8 0
check_report 1v0 null 0
check_report sp-6v6 null 0
CONFIRM_ONLY=false
check_report 6v0 0.75 0

# Segment boundaries exclude earlier updates. A short rehearsal still appears.
segment_start_update=10
cat > "$copy/checkpoints/metrics.jsonl" <<'JSON'
{"event":"update","update":10,"stage":"1v0","rewards":{"FormationKeeping":{"active_share":0}}}
{"event":"update","update":11,"stage":"5v0-entry","rewards":{"FormationKeeping":{"active_share":0.6}}}
{"event":"update","update":12,"stage":"5v0-entry","rewards":{"FormationKeeping":{"active_share":0.5}}}
{"event":"evaluation","update":12,"stage":"5v0"}
{"event":"update","update":13,"stage":"1v0","rewards":{"FormationKeeping":{"active_share":0}}}
JSON
summary="$(describe_training_stages)"
grep -Fxq '| 5v0-entry | 2 | 2 |' <<< "$summary"
grep -Fxq '| 1v0 | 1 | 0 |' <<< "$summary"
