#!/usr/bin/env bash
# Start one vLLM OpenAI-compatible server in the background and wait until
# it answers.
#   bash tools/finetune/gpu/serve_vllm.sh <model folder> <served name> <port> [GPU share]
# Examples (A100/H100 80GB, both models side by side):
#   bash tools/finetune/gpu/serve_vllm.sh models/qwen3.5-9b      qwen-base 8000 0.42
#   bash tools/finetune/gpu/serve_vllm.sh models/qwen3.5-9b-lora qwen-lora 8001 0.42
# One model alone (or a 48 GB GPU): leave the share at its default, 0.85.
# Log: logs/vllm_<served name>.log     Stop all: pkill -f "vllm serve"
set -euo pipefail
FOLDER=${1:?model folder}
NAME=${2:?served model name}
PORT=${3:?port}
SHARE=${4:-0.85}
CONTEXT=${CONTEXT:-32768}
mkdir -p logs
LOG="logs/vllm_${NAME}.log"

nohup vllm serve "$FOLDER" --served-model-name "$NAME" --port "$PORT" \
    --gpu-memory-utilization "$SHARE" --max-model-len "$CONTEXT" \
    --limit-mm-per-prompt '{"image": 2}' > "$LOG" 2>&1 &
echo "starting $NAME on port $PORT (log: $LOG)"

for _ in $(seq 1 120); do
    if curl -s "http://localhost:${PORT}/v1/models" | grep -q "$NAME"; then
        echo "$NAME is ready on port $PORT"
        exit 0
    fi
    if ! pgrep -f "served-model-name $NAME" > /dev/null; then
        echo "vLLM exited; last lines of $LOG:"; tail -n 30 "$LOG"; exit 1
    fi
    sleep 5
done
echo "$NAME did not answer within 10 minutes; see $LOG"
exit 1
