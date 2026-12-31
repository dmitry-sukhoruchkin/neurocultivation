#!/usr/bin/env bash
set -euo pipefail

export CACF_SANDBOX_HOST="${CACF_SANDBOX_HOST:-0.0.0.0}"
export CACF_SANDBOX_PORT="${CACF_SANDBOX_PORT:-8765}"
export CACF_LOCAL_SANDBOX_URL="${CACF_LOCAL_SANDBOX_URL:-http://127.0.0.1:${CACF_SANDBOX_PORT}}"
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export CACF_PROJECTOR_PATH="${CACF_PROJECTOR_PATH:-/workspace/hf_cache/cacf_projector.pt}"

mkdir -p "${HF_HOME}" 2>/dev/null || true

# Auto-generate a strong per-boot shared token so the Next.js server proxy authenticates
# automatically with the co-located sandbox without requiring users to copy/paste tokens.
if [ -z "${CACF_SANDBOX_TOKEN:-}" ]; then
  CACF_SANDBOX_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
  export CACF_SANDBOX_TOKEN
fi
export CACF_LOCAL_SANDBOX_TOKEN="${CACF_LOCAL_SANDBOX_TOKEN:-${CACF_SANDBOX_TOKEN}}"

if [ -n "${RUNPOD_POD_ID:-}" ] && [ -z "${CACF_ALLOWED_ORIGIN:-}" ]; then
  export CACF_ALLOWED_ORIGIN="https://${RUNPOD_POD_ID}-3000.proxy.runpod.net"
fi

echo "================================================================"
echo "Neurocultivation / CACF v1.6 All-in-One (PyTorch inputs_embeds)"
if [ -n "${RUNPOD_POD_ID:-}" ]; then
  echo "Frontend UI URL : https://${RUNPOD_POD_ID}-3000.proxy.runpod.net"
  echo "Sandbox API URL : https://${RUNPOD_POD_ID}-8765.proxy.runpod.net"
else
  echo "Frontend UI URL : http://localhost:${PORT:-3000}"
  echo "Sandbox API URL : http://localhost:${CACF_SANDBOX_PORT}"
fi
echo "Coupling Mode   : Neural FM (140-D) -> CrossModalProjector -> inputs_embeds"
echo "Auto-Auth Mode  : Enabled (zero token copy/paste inside pod)"
echo "================================================================"

python3 /app/sandbox/cacf_sandbox_worker.py &
SANDBOX_PID=$!

cd /app/frontend
node server.js &
FRONTEND_PID=$!

cleanup() {
  kill "$SANDBOX_PID" "$FRONTEND_PID" 2>/dev/null || true
  wait "$SANDBOX_PID" "$FRONTEND_PID" 2>/dev/null || true
}
trap cleanup SIGTERM SIGINT

wait -n "$SANDBOX_PID" "$FRONTEND_PID"
cleanup
