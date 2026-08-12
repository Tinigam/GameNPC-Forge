#!/bin/bash
# Qwen3-4B-Instruct-2507 + 4-bit QLoRA 全链（SFT -> DPO -> 自动评测）
# 产物与 1.7B 主线隔离：adapter 在 checkpoints/lora_4b/，评测结果独立文件
cd /c/WorkSpace/Projects/GameNPC-Forge-Arknight || exit 1
export PYTHONIOENCODING=utf-8
export HF_HUB_DISABLE_SYMLINKS=1
LOG=docs/experiments/logs/qlora_4b_chain.log
echo "===== 链启动 $(date) =====" >> "$LOG"
./.venv/Scripts/python -u src/sft_trainer.py --config configs/sft_4b.yaml >> "$LOG" 2>&1 \
  && ./.venv/Scripts/python -u src/dpo_trainer.py --config configs/dpo_4b.yaml >> "$LOG" 2>&1 \
  && ./.venv/Scripts/python -u -m src.eval.run_eval --operators all \
       --model-name Qwen/Qwen3-4B-Instruct-2507 --load-in-4bit \
       --ckpt-dir checkpoints/lora_4b \
       --output docs/experiments/results_qwen3_4b_qlora.json >> "$LOG" 2>&1
echo "===== 链结束 $(date) exit=$? =====" >> "$LOG"
