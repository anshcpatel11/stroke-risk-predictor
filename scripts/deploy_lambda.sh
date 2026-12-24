#!/usr/bin/env bash
# deploy_lambda.sh — build api.py into a container image and deploy it to AWS
# Lambda behind a public Function URL. Idempotent: safe to re-run; every step
# creates the resource if missing or updates it in place.
#
# Usage:   scripts/deploy_lambda.sh
# Env overrides (all optional):
#   AWS_REGION      default: the AWS CLI's configured region (aws configure get region)
#   FUNCTION_NAME   default: stroke-risk-api
#   ECR_REPO        default: stroke-risk-api
#   ROLE_NAME       default: stroke-risk-api-lambda-role
#
# Requires: aws CLI v2 (configured), docker with buildx, jq, git.
# The account ID is looked up at runtime and never written to disk.
set -euo pipefail

cd "$(dirname "$0")/.."

REGION="${AWS_REGION:-$(aws configure get region 2>/dev/null || true)}"
if [[ -z "$REGION" ]]; then
  echo "No AWS region: set one with 'aws configure set region <region>' or export AWS_REGION." >&2
  exit 1
fi
echo "Region: $REGION"
FUNCTION_NAME="${FUNCTION_NAME:-stroke-risk-api}"
ECR_REPO="${ECR_REPO:-stroke-risk-api}"
ROLE_NAME="${ROLE_NAME:-stroke-risk-api-lambda-role}"
MEMORY_MB=1024
TIMEOUT_S=30
RESERVED_CONCURRENCY=2
LOG_RETENTION_DAYS=7

export AWS_REGION="$REGION" AWS_PAGER=""

log() { printf '\n==> %s\n' "$*"; }

for bin in aws docker jq git; do
  command -v "$bin" >/dev/null || { echo "missing dependency: $bin" >&2; exit 1; }
done

ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
REGISTRY="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com"
REPO_URI="${REGISTRY}/${ECR_REPO}"
TAG="$(git rev-parse --short HEAD)-$(date -u +%Y%m%d%H%M%S)"

# ---------------------------------------------------------------- ECR repo
log "ECR repository: $ECR_REPO"
if ! aws ecr describe-repositories --repository-names "$ECR_REPO" >/dev/null 2>&1; then
  aws ecr create-repository --repository-name "$ECR_REPO" \
    --image-scanning-configuration scanOnPush=true \
    --image-tag-mutability MUTABLE >/dev/null
  echo "created"
else
  echo "exists"
fi

aws ecr put-lifecycle-policy --repository-name "$ECR_REPO" --lifecycle-policy-text '{
  "rules": [{
    "rulePriority": 1,
    "description": "Keep only the 2 most recent images",
    "selection": {"tagStatus": "any", "countType": "imageCountMoreThan", "countNumber": 2},
    "action": {"type": "expire"}
  }]
}' >/dev/null
echo "lifecycle policy: keep last 2 images"

# ---------------------------------------------------------- build and push
log "Building linux/arm64 image ($TAG)"
# Password goes straight from the AWS CLI into docker over stdin; never echoed.
aws ecr get-login-password | docker login --username AWS --password-stdin "$REGISTRY" >/dev/null
# --provenance=false: Lambda rejects the multi-manifest index that buildx
# produces when it attaches provenance attestations.
docker buildx build \
  --platform linux/arm64 \
  --provenance=false \
  -f Dockerfile.lambda \
  -t "${REPO_URI}:${TAG}" \
  --push .

DIGEST=$(aws ecr describe-images --repository-name "$ECR_REPO" --image-ids imageTag="$TAG" \
  --query 'imageDetails[0].imageDigest' --output text)
IMAGE_URI="${REPO_URI}@${DIGEST}"   # deploy by digest so Lambda runs exactly this build
echo "pushed ${ECR_REPO}:${TAG} (${DIGEST})"

# ---------------------------------------------------------- execution role
log "IAM execution role: $ROLE_NAME"
if ! ROLE_ARN=$(aws iam get-role --role-name "$ROLE_NAME" --query Role.Arn --output text 2>/dev/null); then
  ROLE_ARN=$(aws iam create-role --role-name "$ROLE_NAME" \
    --description "Execution role for the $FUNCTION_NAME Lambda (logs only)" \
    --assume-role-policy-document '{
      "Version": "2012-10-17",
      "Statement": [{"Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"}, "Action": "sts:AssumeRole"}]
    }' --query Role.Arn --output text)
  NEW_ROLE=1
  echo "created"
else
  NEW_ROLE=0
  echo "exists"
fi
aws iam attach-role-policy --role-name "$ROLE_NAME" \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
if (( NEW_ROLE )); then
  echo "waiting for the new role to propagate..."
  aws iam wait role-exists --role-name "$ROLE_NAME"
  sleep 10
fi

# -------------------------------------------------------- function
log "Lambda function: $FUNCTION_NAME"
if aws lambda get-function --function-name "$FUNCTION_NAME" >/dev/null 2>&1; then
  aws lambda update-function-code --function-name "$FUNCTION_NAME" \
    --image-uri "$IMAGE_URI" --architectures arm64 >/dev/null
  aws lambda wait function-updated-v2 --function-name "$FUNCTION_NAME"
  aws lambda update-function-configuration --function-name "$FUNCTION_NAME" \
    --role "$ROLE_ARN" --memory-size "$MEMORY_MB" --timeout "$TIMEOUT_S" >/dev/null
  aws lambda wait function-updated-v2 --function-name "$FUNCTION_NAME"
  echo "updated"
else
  # A freshly created role can take a few more seconds before Lambda can assume it.
  ERR=$(mktemp)
  for attempt in 1 2 3 4 5 6; do
    if aws lambda create-function --function-name "$FUNCTION_NAME" \
         --package-type Image --code ImageUri="$IMAGE_URI" \
         --architectures arm64 --role "$ROLE_ARN" \
         --memory-size "$MEMORY_MB" --timeout "$TIMEOUT_S" >/dev/null 2>"$ERR"; then
      break
    fi
    if grep -q "cannot be assumed" "$ERR" && (( attempt < 6 )); then
      echo "role not assumable yet, retrying in 10s..."; sleep 10
    else
      cat "$ERR" >&2; rm -f "$ERR"; exit 1
    fi
  done
  rm -f "$ERR"
  aws lambda wait function-active-v2 --function-name "$FUNCTION_NAME"
  echo "created"
fi

# --------------------------------------------------- reserved concurrency
log "Reserved concurrency: $RESERVED_CONCURRENCY"
# New accounts have an account-wide concurrency quota of 10, and Lambda keeps
# at least 10 unreserved, so any reservation is refused until the quota is
# raised (Service Quotas > Lambda > Concurrent executions). In that case the
# account quota itself caps this function at 10, so warn and carry on.
if ! out=$(aws lambda put-function-concurrency --function-name "$FUNCTION_NAME" \
             --reserved-concurrent-executions "$RESERVED_CONCURRENCY" 2>&1 >/dev/null); then
  if grep -q "UnreservedConcurrentExecution below its minimum" <<<"$out"; then
    echo "WARNING: not set: the account's concurrency quota is too low to reserve any." >&2
    echo "         The function is capped by the account-wide quota instead." >&2
  else
    echo "$out" >&2; exit 1
  fi
else
  echo "set"
fi

# --------------------------------------------------------- function URL
log "Function URL (auth NONE)"
if ! FUNCTION_URL=$(aws lambda get-function-url-config --function-name "$FUNCTION_NAME" \
                     --query FunctionUrl --output text 2>/dev/null); then
  FUNCTION_URL=$(aws lambda create-function-url-config --function-name "$FUNCTION_NAME" \
    --auth-type NONE --query FunctionUrl --output text)
  echo "created"
else
  aws lambda update-function-url-config --function-name "$FUNCTION_NAME" --auth-type NONE >/dev/null
  echo "exists"
fi

# Public access needs resource-policy statements. AWS now requires both
# InvokeFunctionUrl and InvokeFunction (restricted to calls via the URL).
add_permission() {
  local out
  if ! out=$(aws lambda add-permission --function-name "$FUNCTION_NAME" "$@" 2>&1 >/dev/null); then
    grep -q ResourceConflictException <<<"$out" || { echo "$out" >&2; exit 1; }
  fi
}
add_permission --statement-id FunctionURLAllowPublicAccess \
  --action lambda:InvokeFunctionUrl --principal '*' --function-url-auth-type NONE
add_permission --statement-id FunctionURLAllowInvokeAction \
  --action lambda:InvokeFunction --principal '*' --invoked-via-function-url
echo "public invoke permissions in place"

# --------------------------------------------------------- log retention
log "CloudWatch log retention: $LOG_RETENTION_DAYS days"
LOG_GROUP="/aws/lambda/${FUNCTION_NAME}"
if ! out=$(aws logs create-log-group --log-group-name "$LOG_GROUP" 2>&1); then
  grep -q ResourceAlreadyExistsException <<<"$out" || { echo "$out" >&2; exit 1; }
fi
aws logs put-retention-policy --log-group-name "$LOG_GROUP" --retention-in-days "$LOG_RETENTION_DAYS"
echo "set"

log "Deployed $FUNCTION_NAME (${ECR_REPO}:${TAG})"
echo "Function URL: ${FUNCTION_URL}"
echo "Smoke test:   scripts/smoke_test_live.sh ${FUNCTION_URL}"
