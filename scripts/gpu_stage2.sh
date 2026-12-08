#!/usr/bin/env bash
# Second half of the GPU stage: Phase 2 setting D (capped) + Phase 4.
# Setting D runs every sub-call as a nested RLM with the local model as its root; with
# the default 50 sub-calls x 8 nested steps, and Ollama serving one request at a time,
# one question takes hours. So D is capped at 10 sub-calls x 5 nested steps.
#   bash scripts/gpu_stage2.sh run_A run_B run_C > traces/gpu_stage2.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
export RLM_EMBED_CPU=1
export USE_HUB_KERNELS=0
A_RUN=$1; B_RUN=$2; C_RUN=$3

run() {  # label, extra args...
  local label=$1; shift
  local log="traces/eval_${label}.log"
  uv run python -u -m evals.run_eval "$@" --label "$label" > "$log" 2>&1
  local rid; rid=$(head -1 "$log" | awk '{print $2}')
  echo "$label $rid"; grep -E "^[a-z_]+ +(train|heldout)|total" "$log" || true
  eval "RUN_${label//-/_}=$rid"
}

echo "== Phase 2 D (capped)"
run D --tasks reviews_llm --variant train --lengths 100000 --seeds 0 1 2 --methods rlm \
  --root root --sub sub --max-depth 2 --max-subcalls 10 --nested-max-steps 5 --max-cost 2
uv run python -m evals.plot_phase2 --runs "$A_RUN" "$B_RUN" "$C_RUN" "$RUN_D" --out docs/phase2.svg

echo "== free VRAM for training"
for m in $(curl -s http://127.0.0.1:11434/api/ps | python -c "import sys,json; print(' '.join(m['name'] for m in json.load(sys.stdin)['models']))"); do
  curl -s http://127.0.0.1:11434/api/generate -d "{\"model\":\"$m\",\"keep_alive\":0}" > /dev/null
done

echo "== Phase 4 training"
uv run --group train python -u -m training.sft --data training/data/sft.jsonl \
  --model Qwen/Qwen3-1.7B --out training/runs/qwen3-1.7b-rlm --max-len 4096 --epochs 2

echo "== Phase 4 eval matrix (student as root, Haiku sub-calls)"
P4="--tasks needle aggregation reviews --variant heldout --lengths 30000 60000 --seeds 0 1 --methods rlm \
    --root student --root-4bit no --sub claude_cli:haiku --max-steps 10 --output-chars 2500 \
    --bank skills/data/bank.json --k 2 --max-cost 2"
run p4-base-noskill $P4 --root-adapter "" --memory none
run p4-base-skill   $P4 --root-adapter "" --memory skills
run p4-sft-noskill  $P4 --root-adapter training/runs/qwen3-1.7b-rlm --memory none
run p4-sft-skill    $P4 --root-adapter training/runs/qwen3-1.7b-rlm --memory skills
uv run python -m evals.summarize --by label --markdown --runs \
  "$RUN_p4_base_noskill" "$RUN_p4_base_skill" "$RUN_p4_sft_noskill" "$RUN_p4_sft_skill"
echo "== done"
