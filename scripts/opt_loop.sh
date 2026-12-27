#!/usr/bin/env bash
# opt_loop.sh — Sequential unattended optimization loop for nemochonk-engine.
# Chains handoff_v<N-1>.md -> handoff_v<N>.md using agy + Codex CLI (gpt-6.3-astra).
#
# Primary targets:
#   1. Non-greedy PROSE thinking decode tok/s at temperature=1.0 across C=1, C=2, C=3, C=4
#   2. Prefill tok/s (2K, 4K, 8K+ cold & cached)
#
# Usage:
#   ./scripts/opt_loop.sh
#   NUM_ROUNDS=5 EFFORT=high CODEX_EVERY=1 CODEX_MODEL="gpt-6.3-astra" ./scripts/opt_loop.sh
#   tmux new -s nemochonk-opt 'cd /home/mia/models/NemoChonk-Flash && NUM_ROUNDS=5 EFFORT=high CODEX_EVERY=1 CODEX_MODEL="gpt-6.3-astra" CODEX_TURNS=3 ./scripts/opt_loop.sh'
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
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

NUM_ROUNDS="${NUM_ROUNDS:-5}"
END_ROUND=$((START_ROUND + NUM_ROUNDS - 1))
PRINT_TIMEOUT="${PRINT_TIMEOUT:-0s}"
MODEL="${MODEL:-}"
EFFORT="${EFFORT:-high}"
REPORT_PREFIX="${REPORT_PREFIX:-docs/opt_fitq_tp2_round}"
OBJECTIVE="${OBJECTIVE:-improve FITQ 2.0 TP=2 **non-greedy prose thinking decode tok/s at temperature=1.0 (C=1..C=4)**, **code decode tok/s (T=0.7/1.0)**, and **cold prefill tok/s (3K–13K+)**}"
EXTRA_NOTE="${EXTRA_NOTE:-}"
CONSULT_EXTRA="${CONSULT_EXTRA:-}"
PROMPT_FILE="${PROMPT_FILE:-scripts/prompt_flash_fitq_tp2.md}"
if [[ -n "$PROMPT_FILE" && ! -f "$PROMPT_FILE" ]]; then
  echo "ERROR: PROMPT_FILE '${PROMPT_FILE}' does not exist." >&2
  exit 1
fi

CONSULT_CLI="${CONSULT_CLI:-codex}"          # codex | claude
CODEX_EVERY="${CODEX_EVERY:-1}"
CODEX_MODEL="${CODEX_MODEL:-gpt-6.3-astra}"
CODEX_EFFORT="${CODEX_EFFORT:-high}"
CODEX_TURNS="${CODEX_TURNS:-3}"
CODEX_BEFORE_FIRST="${CODEX_BEFORE_FIRST:-$( (( CODEX_EVERY == 1 )) && echo 1 || echo 0 )}"

if [[ "$CONSULT_CLI" == "claude" ]]; then
  CONSULT_LABEL="Claude Code CLI"
  CONSULT_PREFIX="claude_consult"
  CONSULT_CMD_HINT="\`claude -p --model ${CODEX_MODEL} --effort ${CODEX_EFFORT} --session-id <UUID> --dangerously-skip-permissions\` on Turn 1 (generate a fresh UUID via \`uuidgen\`), and \`claude -p --model ${CODEX_MODEL} --effort ${CODEX_EFFORT} --resume <UUID> --dangerously-skip-permissions\` on Turns 2..${CODEX_TURNS}"
  if (( CODEX_EVERY > 0 )) && ! command -v claude >/dev/null 2>&1; then
    echo "WARN: 'claude' CLI not found in PATH." >&2
  fi
else
  CONSULT_LABEL="Codex CLI"
  CONSULT_PREFIX="codex_consult"
  CONSULT_CMD_HINT="\`codex exec -m ${CODEX_MODEL} -c model_reasoning_effort=\"${CODEX_EFFORT}\"\` (use \`codex exec resume --last\` or thread ID for follow-up turns)"
  if (( CODEX_EVERY > 0 )) && ! command -v codex >/dev/null 2>&1; then
    echo "WARN: 'codex' CLI not found in PATH. Install Codex CLI (or add it to PATH) before running, or set CODEX_EVERY=0 to disable." >&2
  fi
fi

AGY_FLAGS=(
  --dangerously-skip-permissions
  --print-timeout "$PRINT_TIMEOUT"
)
[[ -n "$MODEL" ]]  && AGY_FLAGS+=(--model "$MODEL")
[[ -n "$EFFORT" ]] && AGY_FLAGS+=(--effort "$EFFORT")

PENDING_CONSULT=""

# Optional pre-round-1 consultation so consult CLI feeds directly into Round 1 too (default when CODEX_EVERY=1)
if (( CODEX_EVERY > 0 && CODEX_BEFORE_FIRST == 1 )); then
  INIT_HANDOFF="handoff_v$((START_ROUND - 1)).md"
  [[ -f "$INIT_HANDOFF" ]] || INIT_HANDOFF="$(ls -1v handoff_v*.md 2>/dev/null | tail -n 1 || true)"
  INIT_CONSULT_OUT="docs/${CONSULT_PREFIX}_v$((START_ROUND - 1)).md"
  INIT_CONSULT_LOG="logs/${CONSULT_PREFIX}_v$((START_ROUND - 1)).log"

  echo "============================================================"
  echo "[$(date '+%F %T')] Running initial ${CONSULT_LABEL} consultation before Round 1 (v${START_ROUND})"
  echo "  Model         : ${CODEX_MODEL} (${CODEX_TURNS} back-and-forth turns, effort=${CODEX_EFFORT})"
  echo "  Input handoff : ${INIT_HANDOFF:-<none>}"
  echo "  Output notes  : ${INIT_CONSULT_OUT}"
  echo "============================================================"

  INIT_CONSULT_PROMPT=$(cat <<C0_EOF
You are doing an initial deep technical brainstorming & critique session with ${CONSULT_LABEL} (model: ${CODEX_MODEL}, effort: ${CODEX_EFFORT}) before optimization round v${START_ROUND} on nemochonk-engine.

Read ${INIT_HANDOFF:-README.md} (and handoff_v14.md for the last TP=2 baseline) and inspect the codebase in \`${ROOT_DIR}\` (Makefile, include/nc_*.h, src/engine.cu, src/kernels/*.cu, src/rdma_mesh.cpp, src/tp_comm.cpp, start-flash-fitq-tp2.sh, start-flash-tp4.sh, scripts/tp4_*.sh, server/http_server.py) so you know the exact live FITQ 2.0 TP=2 target architecture (spark1 + spark2) and constraints.

Then conduct a **${CODEX_TURNS}-turn back-and-forth dialogue** with ${CONSULT_LABEL} using ${CONSULT_CMD_HINT} (remind ${CONSULT_LABEL} NOT to edit any files or restart any services during this consultation):
- **Turn 1:** Send ${CONSULT_LABEL} a concise summary of the current architecture, GB10 hardware roofline, current live numbers (decode prose T=1.0 thinking on, decode code, and prefill tok/s), and already-retired ideas from ${INIT_HANDOFF:-README.md}. ${CONSULT_EXTRA} Ask for 5–8 highest-ROI CUDA / RDMA / algorithmic / systems optimization ideas targeting: ${OBJECTIVE}.
- **Turns 2..${CODEX_TURNS}:** Fact-check every suggestion against the real CUDA/RDMA kernels in \`${ROOT_DIR}\`, register/SMEM budgets, exact Mistral math, unbiased T=1.0 verification, and live GB10 roofline. Push back on anything infeasible, quality-degrading, or already implemented; converge on the sharpest, highest-ROI ideas.

Do NOT modify any code or restart the server during this consultation step.
Write the final distilled, ranked recommendations (with exact file paths, roofline math, risks, and expected impact on T=1.0 thinking prose, code, and prefill) into ${INIT_CONSULT_OUT}.
C0_EOF
)
  set +e
  agy -p "$INIT_CONSULT_PROMPT" "${AGY_FLAGS[@]}" 2>&1 | tee "$INIT_CONSULT_LOG"
  crc0=${PIPESTATUS[0]}
  set -e
  if (( crc0 == 0 )) && [[ -f "$INIT_CONSULT_OUT" ]]; then
    PENDING_CONSULT="$INIT_CONSULT_OUT"
    echo "[$(date '+%F %T')] Initial ${CONSULT_LABEL} consultation saved to ${INIT_CONSULT_OUT}; will feed into round v${START_ROUND}."
  else
    echo "[$(date '+%F %T')] WARN: Initial ${CONSULT_LABEL} consultation failed (exit ${crc0}); continuing to round v${START_ROUND}." >&2
  fi
fi

for (( idx=1; idx<=NUM_ROUNDS; idx++ )); do
  check_stop
  r=$((START_ROUND + idx - 1))
  PREV_HANDOFF="handoff_v$((r - 1)).md"
  if [[ ! -f "$PREV_HANDOFF" ]]; then
    PREV_HANDOFF="$(ls -1v handoff_v*.md 2>/dev/null | tail -n 1 || true)"
  fi

  NEXT_HANDOFF="handoff_v${r}.md"
  REPORT="${REPORT_PREFIX}_${r}.md"
  LOG="logs/opt_round_${r}.log"

  CONSULT_NOTE=""
  if [[ -n "$PENDING_CONSULT" && -f "$PENDING_CONSULT" ]]; then
    CONSULT_NOTE="Also read ${PENDING_CONSULT} (ideas from the recent ${CONSULT_LABEL} ${CODEX_MODEL} brainstorm) and prioritize the strongest verified ideas from it alongside your own findings."
  fi

  if [[ -n "$PREV_HANDOFF" && -f "$PREV_HANDOFF" ]]; then
    START_CTX="Read ${PREV_HANDOFF}, then your objective is to find and implement ways to ${OBJECTIVE}."
  else
    START_CTX="Explore the repository (starting with README.md), then your objective is to find and implement ways to ${OBJECTIVE}."
  fi

  echo "============================================================"
  echo "[$(date '+%F %T')] Starting Round ${idx}/${NUM_ROUNDS} (v${r})"
  echo "  Input handoff : ${PREV_HANDOFF:-<none (round 1)>}"
  [[ -n "$PENDING_CONSULT" ]] && echo "  Codex notes   : ${PENDING_CONSULT}"
  echo "  Report output : ${REPORT}"
  echo "  Next handoff  : ${NEXT_HANDOFF}"
  echo "  Log file      : ${LOG}"
  echo "============================================================"

  if [[ -n "$PROMPT_FILE" && -f "$PROMPT_FILE" ]]; then
    PROMPT="$(cat "$PROMPT_FILE")

Input handoff: ${PREV_HANDOFF:-none}
${CONSULT_NOTE}
${EXTRA_NOTE}
Write your report in ${REPORT}.
After the job is complete end to end, write the results in ${NEXT_HANDOFF}, what worked, what didnt."
  else
    PROMPT=$(cat <<P_EOF
${START_CTX}
${CONSULT_NOTE}
${EXTRA_NOTE}

Your goal is to find and implement ways to ${OBJECTIVE} in \`${ROOT_DIR}\` for FITQ 2.0 TP=2 (\`spark1\` + \`spark2\`).

## Priorities
1. **PRIMARY — Non-greedy PROSE thinking decode tok/s at \`temperature=1.0\`** (model naturally emits \`[THINK]...[/THINK]\` reasoning + prose) across **C=1** (primary) and **C=2..C=4** concurrent sessions.
   - Must keep target sampling **100% mathematically lossless/unbiased** (\`TV = 0\`).
   - Measure across **multiple seeds** and report **aggregate tok/s**, **per-stream tok/s**, **MTP acceptance rate**, and **E[committed]/step**.
2. **Decode — Code (\`T=0.7\` and \`T=1.0\`, thinking ON).**
3. **Prefill tok/s** across realistic cold prompt lengths (**3K, 3.5K, 7K, 13K+** with zero prefix cache hit).
4. **CONSTRAINTS:**
   - Compile cleanly with \`make -j\$(nproc) TARGET=spark\` (**0 errors, 0 warnings, 0 register spills** on hot FITQ kernels).
   - Keep **all \`61/61\` \`./build/test_kernels\` parity tests passing** (add unit tests for every new kernel).
   - Deploy live via **\`NO_ANIM=1 ./start-flash-fitq-tp2.sh\`** on \`0.0.0.0:8888\` (\`spark1\` + \`spark2\`, NFSv4.2 \`:2053\`, \`131072\` ctx, \`2048\` KV pages, \`4\` concurrent slots, \`PCA-256\` enabled, \`MemAvailable >= 12.0 GiB\` on both ranks).
   - **Clean revert rule:** NEVER run \`git checkout -- <file>\`; snapshot files before editing! Revert anything neutral or regressive and document why in ${NEXT_HANDOFF}.

Write your full profiling analysis, ceiling math, and implementation plan in ${REPORT}.
Then execute end-to-end unattended: build, verify \`./build/test_kernels\`, deploy via \`NO_ANIM=1 ./start-flash-fitq-tp2.sh\`, and run live before/after benchmarks.
After the round is complete, write the results in ${NEXT_HANDOFF} (before/after tables, what worked, what was reverted, and the top remaining bottlenecks for the next round).
P_EOF
)
  fi

  set +e
  agy -p "$PROMPT" "${AGY_FLAGS[@]}" 2>&1 | tee "$LOG"
  rc=${PIPESTATUS[0]}
  set -e

  echo "[$(date '+%F %T')] Finished Round ${idx}/${NUM_ROUNDS} (v${r}, exit code: ${rc})."
  if (( rc != 0 )); then
    echo "[$(date '+%F %T')] Round v${r} exited non-zero (${rc}); stopping loop." >&2
    exit "$rc"
  fi

  check_stop

  PENDING_CONSULT=""

  # After every CODEX_EVERY rounds (except after the final round), consult Codex/Claude CLI back-and-forth
  if (( CODEX_EVERY > 0 && idx % CODEX_EVERY == 0 && idx < NUM_ROUNDS )); then
    LATEST_HANDOFF="$NEXT_HANDOFF"
    [[ -f "$LATEST_HANDOFF" ]] || LATEST_HANDOFF="$(ls -1v handoff_v*.md 2>/dev/null | tail -n 1 || true)"
    CONSULT_OUT="docs/${CONSULT_PREFIX}_v${r}.md"
    CONSULT_LOG="logs/${CONSULT_PREFIX}_v${r}.log"

    echo "============================================================"
    echo "[$(date '+%F %T')] Running ${CONSULT_LABEL} consultation after round ${idx} (v${r})"
    echo "  Model         : ${CODEX_MODEL} (${CODEX_TURNS} back-and-forth turns, effort=${CODEX_EFFORT})"
    echo "  Input handoff : ${LATEST_HANDOFF:-<none>}"
    echo "  Output notes  : ${CONSULT_OUT}"
    echo "============================================================"

    CONSULT_PROMPT=$(cat <<C_EOF
You are doing a deep technical brainstorming & critique session with ${CONSULT_LABEL} (model: ${CODEX_MODEL}, effort: ${CODEX_EFFORT}) after completing optimization round v${r} on nemochonk-engine.

Read ${LATEST_HANDOFF:-README.md} and ${REPORT} first so you know every optimization already landed, the exact decode (\`T=1.0\` thinking prose, code, concurrency) and prefill (4K–16K) numbers, per-stage profiling, and what was already rejected/reverted.

Then conduct a **${CODEX_TURNS}-turn back-and-forth dialogue** with ${CONSULT_LABEL} using ${CONSULT_CMD_HINT} (remind ${CONSULT_LABEL} NOT to edit any files or restart any services during this consultation):
- **Turn 1:** Send ${CONSULT_LABEL} a concise summary of the architecture, current benchmark numbers (decode prose \`T=1.0\` thinking on, decode code, and cold prefill 3K–13K), per-stage latency breakdown, and failed attempts from ${LATEST_HANDOFF:-README.md}. ${CONSULT_EXTRA} Ask for 5–8 concrete, high-ROI ideas focused on UNEXPLORED frontiers targeting: ${OBJECTIVE} (banning quality degradation and sub-0.5 ms micro-tweaks on already-saturated kernels).
- **Turns 2..${CODEX_TURNS}:** Inspect the actual source files in \`${ROOT_DIR}\` to fact-check every idea (register/SMEM limits, exact Mistral math, unbiased \`T=1.0\` verification, GB10 TP=2 hardware limits on spark1 + spark2), push back on anything infeasible, quality-degrading, or already done, share exact code/numbers back, and converge on the top 2–3 highest-ROI bets for Round v$((r + 1)).

Do NOT modify any code or restart the server during this consultation step.
Write the final distilled, ranked recommendations (with exact file paths, roofline math, risks, and expected impact) into ${CONSULT_OUT}.
C_EOF
)

    set +e
    agy -p "$CONSULT_PROMPT" "${AGY_FLAGS[@]}" 2>&1 | tee "$CONSULT_LOG"
    crc=${PIPESTATUS[0]}
    set -e

    if (( crc == 0 )) && [[ -f "$CONSULT_OUT" ]]; then
      PENDING_CONSULT="$CONSULT_OUT"
      echo "[$(date '+%F %T')] ${CONSULT_LABEL} consultation saved to ${CONSULT_OUT}; will feed into round v$((r + 1))."
    else
      echo "[$(date '+%F %T')] WARN: ${CONSULT_LABEL} consultation failed (exit ${crc}); continuing to next round without it." >&2
    fi
  fi
done

echo "[$(date '+%F %T')] All ${NUM_ROUNDS} rounds (${START_ROUND}..${END_ROUND}) complete."
