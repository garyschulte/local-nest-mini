#!/usr/bin/env bash
# Benchmark installed Ollama models with a voice-assistant-sized prompt.
#
# Usage: host/bench-ollama.sh [model ...]     (default: every model in `ollama list`)
# Env:   OLLAMA_URL (http://127.0.0.1:11434), NOTES (60 ≈ 1000 prompt tokens),
#        TIMEOUT per request in seconds (900), RESULTS output TSV path.
#
# Each model runs twice with the same prompt: "cold" measures real prompt
# processing (prefill); "warm" shows the effect of Ollama's prompt cache.
# The model is unloaded afterwards so the next one has the memory to itself.
set -uo pipefail

OLLAMA_URL="${OLLAMA_URL:-http://127.0.0.1:11434}"
NOTES="${NOTES:-60}"
TIMEOUT="${TIMEOUT:-900}"
RESULTS="${RESULTS:-ollama-bench-$(date +%Y%m%d-%H%M%S).tsv}"

for cmd in ollama curl jq; do
  command -v "$cmd" >/dev/null || { echo "missing required command: $cmd" >&2; exit 1; }
done

models=()
if (($#)); then
  models=("$@")
else
  while read -r name; do
    [[ -n "$name" ]] && models+=("$name")
  done < <(ollama list | awk 'NR > 1 { print $1 }')
fi
((${#models[@]})) || { echo "no models installed" >&2; exit 1; }

prompt="Background notes:"
for ((i = 0; i < NOTES; i++)); do
  prompt+=" Note $i: the user asked a short question and got a brief spoken answer."
done
prompt+=$'\nQuestion: why is the sky blue? Answer in two short spoken sentences.'

# generate MODEL THINK  — THINK is "false" to disable thinking, or "" to omit the field.
generate() {
  local body
  body=$(jq -n --arg m "$1" --arg p "$prompt" --arg t "$2" \
    '{model: $m, prompt: $p, stream: false, keep_alive: -1}
     + (if $t == "" then {} else {think: ($t == "true")} end)')
  curl -sS --max-time "$TIMEOUT" "$OLLAMA_URL/api/generate" -d "$body" 2>&1
}

# Seconds and tokens/s from Ollama's nanosecond timings, as TSV:
# load_s prompt_tokens prefill_tps gen_tps total_s(excluding load)
metrics() {
  jq -r '[ (.load_duration // 0) / 1e9,
           (.prompt_eval_count // 0),
           (if (.prompt_eval_duration // 0) > 0
              then .prompt_eval_count / (.prompt_eval_duration / 1e9) else 0 end),
           (if (.eval_duration // 0) > 0
              then .eval_count / (.eval_duration / 1e9) else 0 end),
           ((.total_duration // 0) - (.load_duration // 0)) / 1e9 ]
         | map(if type == "number" then (. * 10 | round / 10) else . end) | @tsv'
}

processor() {
  ollama ps | awk -v m="$1" '$1 == m' |
    grep -oE '[0-9]+%(/[0-9]+%)? (CPU/GPU|GPU|CPU)' | head -1
}

unload() {
  curl -sS --max-time 60 "$OLLAMA_URL/api/generate" \
    -d "$(jq -n --arg m "$1" '{model: $m, keep_alive: 0}')" >/dev/null 2>&1
}

if command -v nvpmodel >/dev/null; then
  echo "Power mode: $(nvpmodel -q 2>/dev/null | head -1 || echo 'unknown (try sudo nvpmodel -q)')"
fi
echo "Prompt: $NOTES notes; ${#models[@]} model(s); results -> $RESULTS"
echo

header=$'model\tprocessor\tthink_off\tload_s\tprompt_tokens\tcold_prefill_tps\tcold_gen_tps\tcold_total_s\twarm_total_s\terror'
printf '%s\n' "$header" >"$RESULTS"

for model in "${models[@]}"; do
  echo "== $model"
  think="false"
  cold=$(generate "$model" "$think")
  # Models without thinking support reject the field; retry without it.
  if jq -e '.error // "" | test("think"; "i")' >/dev/null 2>&1 <<<"$cold"; then
    think=""
    cold=$(generate "$model" "$think")
  fi
  error=$(jq -r '.error // empty' 2>/dev/null <<<"$cold")
  if [[ -z "$error" ]] && ! jq -e '.total_duration' >/dev/null 2>&1 <<<"$cold"; then
    error="unexpected response: ${cold:0:200}"
  fi
  if [[ -n "$error" ]]; then
    echo "   error: $error"
    printf '%s\t-\t-\t-\t-\t-\t-\t-\t-\t%s\n' "$model" "${error//$'\t'/ }" >>"$RESULTS"
    unload "$model"
    continue
  fi

  proc=$(processor "$model")
  IFS=$'\t' read -r load ptok prefill gen total <<<"$(metrics <<<"$cold")"
  warm=$(generate "$model" "$think")
  IFS=$'\t' read -r _ _ _ _ warm_total <<<"$(metrics <<<"$warm" 2>/dev/null)"
  unload "$model"

  printf '   %s | load %ss | %s prompt tokens | prefill %s tok/s | gen %s tok/s | cold %ss | warm %ss\n' \
    "${proc:-?}" "$load" "$ptok" "$prefill" "$gen" "$total" "${warm_total:-?}"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$model" "${proc:-?}" \
    "$([[ -n "$think" ]] && echo yes || echo n/a)" "$load" "$ptok" "$prefill" "$gen" "$total" \
    "${warm_total:-?}" "-" >>"$RESULTS"
done

echo
if command -v column >/dev/null; then
  column -t -s $'\t' "$RESULTS"
else
  cat "$RESULTS"
fi
