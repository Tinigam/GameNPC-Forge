#!/bin/bash
# 修复轮3训练链（分离进程运行，抗会话关闭）
# 由 tools 或手动通过 Start-Process 启动；输出全部进 fix3_chain.log
cd /c/WorkSpace/Projects/GameNPC-Forge-Arknight || exit 1
export PYTHONIOENCODING=utf-8
LOG=docs/experiments/logs/fix3_chain.log
echo "===== 链启动 $(date) =====" >> "$LOG"
./.venv/Scripts/python -u src/sft_trainer.py --config configs/sft.yaml >> "$LOG" 2>&1 \
  && ./.venv/Scripts/python -u src/dpo_trainer.py --config configs/dpo.yaml >> "$LOG" 2>&1 \
  && ./.venv/Scripts/python -u -m src.eval.run_eval --operators all --output docs/experiments/results_fix3.json >> "$LOG" 2>&1
echo "===== 链结束 $(date) exit=$? =====" >> "$LOG"
