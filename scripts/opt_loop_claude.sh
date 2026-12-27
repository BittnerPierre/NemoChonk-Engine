#!/usr/bin/env bash
# opt_loop_claude.sh — Sequential unattended optimization loop driven by Claude Code CLI
# (`claude -p --model <model> --effort <effort> --dangerously-skip-permissions`).
# Chains handoff_v<N-1>.md -> handoff_v<N>.md across NUM_ROUNDS rounds.
set -euo pipefail

export PATH="$HOME/.local/bin:$HOME/.claude/local:$HOME/.npm-global/bin:$PATH"
SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
if [[ "$(basename "$SCRIPT_DIR")" == "scripts" ]]; then
  ROOT_DIR="$(dirname "$SCRIPT_DIR")"
else
  ROOT_DIR="$SCRIPT_DIR"
fi
cd "$ROOT_DIR"
mkdir -p logs docs

STOP_FILE="${STOP_FILE:-logs/.opt_stop}"
check_stop() {
  if [[ -f "$STOP_FILE" ]]; then
    echo "[$(date '+%F %T')] Stop requested via ${STOP_FILE}; exiting gracefully."
    rm -f "$STOP_FILE"
    exit 0
  fi
}

CLAUDE_BIN="${CLAUDE_BIN:-claude}"
if ! command -v "$CLAUDE_BIN" >/dev/null 2>&1; then
  echo "ERROR: '${CLAUDE_BIN}' CLI not found in PATH." >&2
  echo "Install Claude Code CLI first (e.g. 'curl -fsSL https://claude.ai/install.sh | bash' or 'npm install -g @anthropic-ai/claude-code') and run 'claude login'." >&2
  exit 1
fi

# Default START_ROUND to (highest existing handoff_v*.md number + 1)
if [[ -z "${START_ROUND:-}" ]]; then
  latest_num=0
  for f in handoff_v*.md; do
    [[ -f "$f" ]] || continue
    n="${f#handoff_v}"
    n="${n%.md}"
    if [[ "$n" =~ ^[0-9]+$ ]] && (( n > latest_num )); then
      latest_num=$n
    fi
  done
  START_ROUND=$((latest_num + 1))
fi

NUM_ROUNDS="${NUM_ROUNDS:-6}"
CLAUDE_MODEL="${CLAUDE_MODEL:-claude-opus-5-6}"
CLAUDE_EFFORT="${CLAUDE_EFFORT:-xhigh}"
REPORT_PREFIX="${REPORT_PREFIX:-docs/opt_fitq_tp2_round}"
PROMPT_FILE="${PROMPT_FILE:-scripts/prompt_flash_fitq_tp2.md}"
EXTRA_NOTE="${EXTRA_NOTE:-}"

if [[ -n "$PROMPT_FILE" && ! -f "$PROMPT_FILE" ]]; then
  echo "ERROR: PROMPT_FILE '${PROMPT_FILE}' does not exist." >&2
  exit 1
fi

CLAUDE_FLAGS=(
  --dangerously-skip-permissions
  --model "$CLAUDE_MODEL"
  --effort "$CLAUDE_EFFORT"
)

for (( idx=1; idx<=NUM_ROUNDS; idx++ )); do
  check_stop
  r=$((START_ROUND + idx - 1))
  PREV_HANDOFF="handoff_v$((r - 1)).md"
  if [[ ! -f "$PREV_HANDOFF" ]]; then
    PREV_HANDOFF="$(ls -1v handoff_v*.md 2>/dev/null | tail -n 1 || true)"
  fi

  NEXT_HANDOFF="handoff_v${r}.md"
  REPORT="${REPORT_PREFIX}_${r}.md"
  LOG="logs/opt_claude_round_${r}.log"

  echo "============================================================"
  echo "[$(date '+%F %T')] Starting Claude Code Round ${idx}/${NUM_ROUNDS} (v${r})"
  echo "  Model         : ${CLAUDE_MODEL} (effort=${CLAUDE_EFFORT})"
  echo "  Input handoff : ${PREV_HANDOFF:-<none>}"
  echo "  Report output : ${REPORT}"
  echo "  Next handoff  : ${NEXT_HANDOFF}"
  echo "  Log file      : ${LOG}"
  echo "============================================================"

  PROMPT="$(cat "$PROMPT_FILE")

Input handoff: ${PREV_HANDOFF:-none}
${EXTRA_NOTE}
Write your full technical report in ${REPORT}.
After the round is complete end to end (compiled, verified, deployed live via NO_ANIM=1 ./start-flash-fitq-tp2.sh, and benchmarked), write the final handoff in ${NEXT_HANDOFF} (before/after tables, what worked, what didn't, and top remaining frontiers)."

  set +e
  "$CLAUDE_BIN" -p "$PROMPT" "${CLAUDE_FLAGS[@]}" 2>&1 | tee "$LOG"
  rc=${PIPESTATUS[0]}
  set -e

  echo "[$(date '+%F %T')] Finished Claude Code Round ${idx}/${NUM_ROUNDS} (v${r}, exit code: ${rc})."
  if (( rc != 0 )); then
    echo "[$(date '+%F %T')] Round v${r} exited non-zero (${rc}); stopping loop." >&2
    exit "$rc"
  fi
done

echo "[$(date '+%F %T')] All ${NUM_ROUNDS} Claude Code rounds (v${START_ROUND}..v$((START_ROUND + NUM_ROUNDS - 1))) completed!"
