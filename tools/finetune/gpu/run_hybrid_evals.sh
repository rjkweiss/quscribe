#!/usr/bin/env bash
# Run the hybrid pipelines side by side on the GPU pod, with the fine-tuned
# Qwen reading every figure (vLLM, from serve_vllm.sh on port 8001):
#   H1  qwen-lora reads; Claude Sonnet writes, verifies and repairs
#   H2  qwen-lora reads; Claude Sonnet writes and repairs; GPT Astra verifies
#   H3  (optional, no GPU) Sonnet does everything but verification; Astra
#       verifies. Add it with RUNS="h1 h2 h3".
# API keys come from the environment only:  export ANTHROPIC_API_KEY=...
#                                            export OPENAI_API_KEY=...
#   bash tools/finetune/gpu/run_hybrid_evals.sh manifests/core.jsonl core
# Smoke test first:  MAX_ITEMS=3 bash tools/finetune/gpu/run_hybrid_evals.sh ...
# STOP_POD=1 stops this pod when every run has finished (needs runpodctl).
set -euo pipefail
MANIFEST=${1:?manifest file}
LABEL=${2:-core}
RUNS=${RUNS:-"h1 h2"}
CONFIGURATION=${CONFIGURATION:-reference_free_repair}
SONNET=${SONNET:-claude-sonnet-5-5}
ASTRA=${ASTRA:-gpt-6.3-astra}
ASTRA_EFFORT=${ASTRA_EFFORT:-medium}
SONNET_PRICE=${SONNET_PRICE:-2,10}
ASTRA_PRICE=${ASTRA_PRICE:-8,40}
MAX_TOKENS=${MAX_TOKENS:-16000}
QWEN="--provider ollama --model qwen-lora --base-url http://localhost:8001/v1"
LIMIT=${MAX_ITEMS:+--max-items $MAX_ITEMS}
mkdir -p logs results/runs

role() {  # role <generator|verifier|repair> <provider> <model> [effort]
    echo "--$1-provider $2 --$1-model $3${4:+ --$1-effort $4}"
}

for run in $RUNS; do
    case $run in
        h1) models="$QWEN $(role generator anthropic "$SONNET") \
                $(role verifier anthropic "$SONNET") \
                $(role repair anthropic "$SONNET")" ;;
        h2) models="$QWEN $(role generator anthropic "$SONNET") \
                $(role verifier openai "$ASTRA" "$ASTRA_EFFORT") \
                $(role repair anthropic "$SONNET")" ;;
        h3) models="--provider anthropic --model $SONNET \
                $(role verifier openai "$ASTRA" "$ASTRA_EFFORT")" ;;
        *) echo "unknown run $run"; exit 1 ;;
    esac
    out="results/runs/hybrid_${run}_${LABEL}_${CONFIGURATION}${MAX_ITEMS:+_smoke}"
    log="logs/hybrid_${run}_${LABEL}${MAX_ITEMS:+_smoke}.log"
    # shellcheck disable=SC2086
    nohup quscribe evaluate --manifest "$MANIFEST" $models \
        --max-output-tokens "$MAX_TOKENS" $LIMIT \
        --configurations "$CONFIGURATION" --output-dir "$out" \
        --price "$SONNET=$SONNET_PRICE" --price "$ASTRA=$ASTRA_PRICE" \
        > "$log" 2>&1 &
    echo "started $run -> $out (log: $log)"
done
echo "Waiting for all runs to finish (tail -f logs/hybrid_*.log)..."
wait || true
for report in results/runs/hybrid_*_"${LABEL}"_*/evaluation_report.md; do
    echo "== $report"; grep '^- \|^| ' "$report" | head -n 12
done
if [[ "${STOP_POD:-0}" == 1 ]] && command -v runpodctl > /dev/null; then
    echo "Stopping the pod."; runpodctl stop pod "$RUNPOD_POD_ID"
fi
