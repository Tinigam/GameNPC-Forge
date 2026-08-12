# -*- coding: utf-8 -*-
"""
SFT-only vs SFT+DPO 消融对照出题（r17 判词后的阶段二预备实验，零训练成本）。

背景：4B 时代从未验证过 DPO 的收益；r13-r17 的能天使爆炸有"DPO 放大口号
倾向"的嫌疑未分离变量。DPO 训练前的 SFT 权重已自动备份为
adapter_sft_backup.pt（见 dpo_trainer.py），本脚本把两侧权重各跑一遍
25 道盲测题，乱序存档，供判词回答两个问题：
    1. DPO 对盲测胜率/干净题数是加分还是减分？
    2. 能天使爆炸在 SFT-only 下是否显著减轻？

产出：docs/experiments/ablation_sft_dpo.json
    每条含 A/B 两条回复与 a_side 字段（"sft"/"dpo"，标明 A 侧归属）。

用法：.venv/Scripts/python -u tools/make_ablation_round.py   # GPU，约 20 分钟
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
EXP = ROOT / "docs" / "experiments"

from tools.blind_test import BLIND_QUESTIONS
from src.inference import NPCManager

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
OUT = EXP / "ablation_sft_dpo.json"


def generate_all(ckpt_dir: str) -> dict:
    """用指定 ckpt 目录的权重，对 25 道题各生成一条回复（int8 基座）。"""
    mgr = NPCManager(model_name=MODEL, ckpt_dir=ckpt_dir, load_in_8bit=True)
    answers = {}
    for i, q in enumerate(BLIND_QUESTIONS, 1):
        answers[i] = mgr.chat(q["operator"], [], q["question"],
                              use_memory=q["use_memory"])
        print(f"[{ckpt_dir} {i}/{len(BLIND_QUESTIONS)}] {q['operator']} 完成")
    del mgr
    import torch
    torch.cuda.empty_cache()  # 8GB 显存放不下两个模型，串行加载
    return answers


def main() -> int:
    if OUT.exists():
        print(f"{OUT} 已存在，为避免覆盖历史存档请先手动删除。")
        return 1

    # 两侧先后生成，题目顺序一致
    sft_answers = generate_all("checkpoints/lora_4b_8bit_sftonly")
    dpo_answers = generate_all("checkpoints/lora_4b_8bit")

    rounds = []
    for i, q in enumerate(BLIND_QUESTIONS, 1):
        a_is_sft = random.random() < 0.5
        rounds.append({
            "round": i, "operator": q["operator"], "question": q["question"],
            "A": sft_answers[i] if a_is_sft else dpo_answers[i],
            "B": dpo_answers[i] if a_is_sft else sft_answers[i],
            "a_side": "sft" if a_is_sft else "dpo",  # A 侧归属，判词后揭晓
        })

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rounds, f, ensure_ascii=False, indent=2)
    print(f"\n[消融] 题目已生成：{OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
