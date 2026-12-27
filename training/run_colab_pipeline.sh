#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/content/training

TEACHER="${TEACHER_MODEL:-Qwen/Qwen2.5-7B-Instruct-AWQ}"
NUM_ENTRIES="${NUM_ENTRIES:-2400}"
EPOCHS="${EPOCHS:-2}"

mkdir -p /content/data /content/results /content/runs /content/exports /content/eval

echo "=== [$(date -u)] COLAB EVALUATION ENGINE PIPELINE START ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader

# --- STAGE A: Teacher Synthesis + Golden Eval + Base Benchmark ---
if [ ! -f /content/results/STAGE_A_DONE ]; then
  echo "=== [$(date -u)] STAGE A: Installing vLLM for synthesis (teacher=$TEACHER) ==="
  python3 -c "import vllm" 2>/dev/null || pip install -q vllm hf_transfer
  pip install -q sentencepiece sacremoses

  if [ ! -f /content/data/train.jsonl ]; then
    python3 -u /content/training/generate_dataset.py \
      --teacher "$TEACHER" \
      --system-prompt-file /content/configs/prompts/mental_eval.system.txt \
      --target-en 1050 \
      --num-adversarial 120 \
      --val-groups 110 \
      --raw-cache /content/data/raw_entries.jsonl \
      --out-train /content/data/train.jsonl \
      --out-val /content/data/val.jsonl
  fi

  if [ ! -f /content/eval/golden_eval.jsonl ]; then
    python3 -u /content/eval/build_golden_eval.py \
      --teacher "$TEACHER" \
      --system-prompt-file /content/configs/prompts/mental_eval.system.txt \
      --out /content/eval/golden_eval.jsonl
  fi

  echo "=== [$(date -u)] STAGE A: Base Qwen3-1.7B baseline eval ==="
  python3 -u /content/training/eval_model.py \
    --backend hf \
    --model Qwen/Qwen3-1.7B \
    --eval-file /content/eval/golden_eval.jsonl \
    --out-json /content/results/base_qwen3_17b.json \
    --label base_qwen3_17b \
    --batch-size 8

  touch /content/results/STAGE_A_DONE
  echo "=== [$(date -u)] STAGE A DONE ==="
fi

# --- STAGE B: Unsloth LoRA Fine-Tune + Merged BF16 Eval ---
if [ ! -f /content/results/STAGE_B_DONE ]; then
  echo "=== [$(date -u)] STAGE B: Installing Unsloth stack ==="
  pip install -q sentencepiece protobuf gguf
  pip install -q --no-deps unsloth unsloth_zoo bitsandbytes peft trl accelerate
  python3 -c 'import unsloth, trl, peft, bitsandbytes; print("UNSLOTH_STACK_OK", unsloth.__version__, trl.__version__)' || \
    pip install -q unsloth trl peft accelerate bitsandbytes

  echo "=== [$(date -u)] STAGE B: Fine-tuning Qwen3-1.7B ==="
  python3 -u /content/training/train_unsloth.py \
    --model Qwen/Qwen3-1.7B \
    --train-file /content/data/train.jsonl \
    --val-file /content/data/val.jsonl \
    --out-dir /content/runs/qwen3-17b \
    --epochs "$EPOCHS" --rank 32

  echo "=== [$(date -u)] STAGE B: Evaluating fine-tuned merged checkpoint ==="
  python3 -u /content/training/eval_model.py \
    --backend hf \
    --model /content/runs/qwen3-17b/merged_bf16 \
    --eval-file /content/eval/golden_eval.jsonl \
    --out-json /content/results/ft_qwen3_17b.json \
    --label ft_qwen3_17b \
    --batch-size 8

  cp -f /content/runs/qwen3-17b/train_summary.json /content/results/train_summary.json
  touch /content/results/STAGE_B_DONE
  echo "=== [$(date -u)] STAGE B DONE ==="
fi

# --- STAGE C: imatrix-Calibrated GGUF Export ---
if [ ! -f /content/exports/STAGE_C_DONE ]; then
  echo "=== [$(date -u)] STAGE C: Exporting domain imatrix GGUFs ==="
  python3 -u /content/training/export_gguf.py \
    --merged-dir /content/runs/qwen3-17b/merged_bf16 \
    --name kerkenez-eval-qwen3-1.7b \
    --val-file /content/data/val.jsonl \
    --out-dir /content/exports \
    --quants IQ4_XS Q4_K_M

  touch /content/exports/STAGE_C_DONE
  echo "=== [$(date -u)] STAGE C DONE ==="
fi

echo "=== [$(date -u)] ALL PIPELINE STAGES COMPLETE ==="
ls -lh /content/exports /content/results /content/data /content/eval
