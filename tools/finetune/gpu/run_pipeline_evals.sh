#!/usr/bin/env bash
# Run the full QuScribe pipeline for the base and the fine-tuned model at the
# same time: one process per (model, configuration), all against the vLLM
# servers from serve_vllm.sh, so vLLM batches their requests.
#   bash tools/finetune/gpu/run_pipeline_evals.sh manifests/core.jsonl core
# Results: results/runs/qwen9b_{base,lora}_<label>_<configuration>/
# Logs:    logs/eval_*.log   (watch with: tail -f logs/eval_*.log)
# EXTRA_ARGS is added to every quscribe evaluate call, e.g. to keep code
# generation and verification on the base model:
#   EXTRA_ARGS="--generator-provider ollama --generator-base-url http://localhost:8000/v1 --generator-model qwen-base"
set -euo pipefail
MANIFEST=${1:?manifest file}
LABEL=${2:-core}
CONFIGURATIONS=${CONFIGURATIONS:-"image_only image_and_text reference_free_repair"}
EXTRA_ARGS=${EXTRA_ARGS:-}
MODELS=${MODELS:-"base:8000 lora:8001"}
mkdir -p logs results/runs

for entry in $MODELS; do
    name=${entry%%:*}; port=${entry##*:}
    for configuration in $CONFIGURATIONS; do
        out="results/runs/qwen9b_${name}_${LABEL}_${configuration}"
        log="logs/eval_${name}_${LABEL}_${configuration}.log"
        nohup quscribe evaluate --manifest "$MANIFEST" \
            --provider ollama --base-url "http://localhost:${port}/v1" \
            --model "qwen-${name}" --max-output-tokens 8192 \
            --configurations "$configuration" --output-dir "$out" \
            $EXTRA_ARGS > "$log" 2>&1 &
        echo "started qwen-${name} / ${configuration} -> ${out}"
    done
done
echo "Waiting for all runs to finish..."
wait
echo "All done. Summary rows:"
for report in results/runs/qwen9b_*_"${LABEL}"_*/evaluation_report.md; do
    echo "$report"; grep '^| ' "$report" | tail -n +3
done
