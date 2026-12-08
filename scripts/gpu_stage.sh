#!/usr/bin/env bash
# Everything left that needs the local GPU, in one go (Phase 2 B/C/D, Phase 4).
#   bash scripts/gpu_stage.sh 2>&1 | tee traces/gpu_stage.log
# Each step prints its eval run id; rerunning skips nothing, so comment out finished steps.
set -euo pipefail
cd "$(dirname "$0")/.."
export RLM_EMBED_CPU=1
export USE_HUB_KERNELS=0   # transformers 5 hub kernels need triton (not on Windows)
A_RUN=run_20261208_053641_1ad6df          # Phase 2 setting A (Sonnet + Haiku), already done
COMMON="--tasks reviews_llm --variant train --lengths 100000 --seeds 0 1 2 --methods rlm"

run() {  # label, extra args...
  local label=$1; shift
  local log="traces/eval_${label}.log"
  uv run python -u -m evals.run_eval "$@" --label "$label" > "$log" 2>&1
  local rid; rid=$(head -1 "$log" | awk '{print $2}')
  echo "$label $rid"; grep -E "^[a-z_]+ +(train|heldout)|total" "$log" || true
  eval "RUN_${label//-/_}=$rid"
}

echo "== Phase 2"
run B $COMMON --root root --sub sub --max-cost 2
run C $COMMON --root sub --sub sub --max-cost 1
run D $COMMON --root root --sub sub --max-depth 2 --max-cost 2
uv run python -m evals.plot_phase2 --runs "$A_RUN" "$RUN_B" "$RUN_C" "$RUN_D" --out docs/phase2.svg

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
