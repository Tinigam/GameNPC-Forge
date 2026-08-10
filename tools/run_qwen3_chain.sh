#!/bin/bash
# Qwen3-1.7B 换基座全链（分离进程运行，抗会话关闭）
# SFT -> DPO -> 自动评测；输出全部进 qwen3_chain.log
# 注意：checkpoints/lora 下旧 1.5B adapter 会被 SFT 覆盖（已备份至 lora_15b_final）
cd /c/WorkSpace/Projects/GameNPC-Forge-Arknight || exit 1
export PYTHONIOENCODING=utf-8
LOG=docs/experiments/logs/qwen3_chain.log
echo "===== 链启动 $(date) =====" >> "$LOG"
./.venv/Scripts/python -u src/sft_trainer.py --config configs/sft.yaml >> "$LOG" 2>&1 \
  && ./.venv/Scripts/python -u src/dpo_trainer.py --config configs/dpo.yaml >> "$LOG" 2>&1 \
  && ./.venv/Scripts/python -u -m src.eval.run_eval --operators all --output docs/experiments/results_qwen3_17b.json >> "$LOG" 2>&1
echo "===== 链结束 $(date) exit=$? =====" >> "$LOG"
