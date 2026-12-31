#!/usr/bin/env bash
# smoke_test_live.sh — check a deployed Stroke Risk Predictor API.
#
# Usage: scripts/smoke_test_live.sh <base-url>
#   e.g. scripts/smoke_test_live.sh https://abc123.lambda-url.us-east-2.on.aws
#        scripts/smoke_test_live.sh http://localhost:8000
#
# Runs GET /health and POST /predict with the high- and low-risk patients from
# test_api.py, checks the risk tier and the probability against the local
# reference values (within a tolerance), checks the served decision threshold
# (the only way to tell the current model bundle from the previous one, whose
# probabilities are identical), and exits non-zero on any failure.
set -euo pipefail

BASE_URL="${1:?usage: $0 <base-url>}"
BASE_URL="${BASE_URL%/}"
TOL="${TOL:-0.005}"   # allowed absolute difference from the reference probability

command -v jq >/dev/null || { echo "jq is required" >&2; exit 2; }

HIGH='{"age":75,"gender":"Male","hypertension":true,"heart_disease":true,"ever_married":"Yes","work_type":"Private","Residence_type":"Urban","avg_glucose_level":220.0,"bmi":32.0,"smoking_status":"smokes"}'
LOW='{"age":25,"gender":"Female","hypertension":false,"heart_disease":false,"ever_married":"No","work_type":"Private","Residence_type":"Urban","avg_glucose_level":85.0,"bmi":22.0,"smoking_status":"never smoked"}'

# Reference outputs from running api.py locally (both the Render Dockerfile and
# Dockerfile.lambda) with the committed model/stroke_pipeline.pkl.
HIGH_P="${HIGH_P:-0.7678}"; HIGH_TIER="High"
LOW_P="${LOW_P:-0.0129}";   LOW_TIER="Low"
# Threshold chosen on training-set out-of-fold predictions. The previous,
# test-tuned model bundle served 0.5656.
THRESHOLD="${THRESHOLD:-0.4977}"

fail=0
pass() { printf '  PASS  %s\n' "$1"; }
bad()  { printf '  FAIL  %s\n' "$1"; fail=1; }

echo "Target: $BASE_URL"

body=$(curl -sS --max-time 30 -w '\n%{http_code}' "$BASE_URL/health") || { bad "GET /health (request error)"; exit 1; }
code=${body##*$'\n'}; json=${body%$'\n'*}
if [[ "$code" == 200 ]] && jq -e '.status=="ok" and .model_loaded==true' <<<"$json" >/dev/null; then
  pass "GET /health -> $json"
else
  bad "GET /health -> HTTP $code $json"
fi

check_predict() {
  local name=$1 payload=$2 want_p=$3 want_tier=$4 want_above=$5
  local body code json
  body=$(curl -sS --max-time 30 -w '\n%{http_code}' -H 'Content-Type: application/json' \
         -d "$payload" "$BASE_URL/predict") || { bad "POST /predict $name (request error)"; return; }
  code=${body##*$'\n'}; json=${body%$'\n'*}
  if [[ "$code" == 200 ]] && jq -e --argjson p "$want_p" --arg t "$want_tier" \
       --argjson tol "$TOL" --argjson above "$want_above" --argjson thr "$THRESHOLD" \
       '(.probability - $p | fabs) <= $tol and .risk_tier == $t and .above_threshold == $above
        and (.threshold - $thr | fabs) <= 0.00005' \
       <<<"$json" >/dev/null; then
    pass "POST /predict $name -> $json"
  else
    bad "POST /predict $name -> HTTP $code $json (expected p~$want_p, tier $want_tier, threshold $THRESHOLD)"
  fi
}

check_predict high-risk "$HIGH" "$HIGH_P" "$HIGH_TIER" true
check_predict low-risk  "$LOW"  "$LOW_P"  "$LOW_TIER"  false

if (( fail )); then echo "Smoke test FAILED"; exit 1; fi
echo "Smoke test passed"
