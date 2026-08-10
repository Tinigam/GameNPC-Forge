# -*- coding: utf-8 -*-
"""
AI 盲判逐轮出题：25 道题固定不变，基座答案从历史轮次存档中复用
（基座模型不变，答过的题永不重跑），微调答案用当前 checkpoint 生成，重新乱序。

不改动历史轮次文件（r1 仍在网站上挂着），产出 docs/experiments/blind_rounds_r{N}.json。

用法：.venv/Scripts/python tools/make_blind_round.py 3   # 生成第 3 轮题目（GPU，约 5 分钟）
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
EXP = ROOT / "docs" / "experiments"

from tools.blind_test import BLIND_QUESTIONS  # 题目在所有轮次中保持一致
from src.inference import NPCManager


def harvest_base_answers() -> dict:
    """从所有历史轮次文件中收集基座答案（swap=True 时 A=基座，False 时 B=基座）。"""
    base_answers = {}
    for path in sorted(EXP.glob("blind_rounds*.json")):
        for r in json.loads(path.read_text(encoding="utf-8")):
            base_answers.setdefault(r["round"], r["A"] if r["swap"] else r["B"])
    return base_answers


def main(round_no: int, fresh_base: bool = False):
    out = EXP / f"blind_rounds_r{round_no}.json"
    if out.exists():
        print(f"{out} 已存在，为避免覆盖历史存档请先手动删除。"); return 1

    # fresh_base=True（换基座后的第一轮）：历史基座答案是旧模型的，全部作废重跑
    base_answers = {} if fresh_base else harvest_base_answers()
    print(f"[r{round_no}] 已复用 {len(base_answers)} 道历史基座答案"
          + ("（--fresh-base：换基座，全部重新生成）" if fresh_base else ""))

    import torch

    # 第一遍：当前 checkpoint 生成全部题目的微调答案
    mgr = NPCManager()
    tuned_answers = {}
    for i, q in enumerate(BLIND_QUESTIONS, 1):
        tuned_answers[i] = mgr.chat(q["operator"], [], q["question"],
                                    use_memory=q["use_memory"])
        print(f"[微调 {i}/{len(BLIND_QUESTIONS)}] {q['operator']} 完成")
    del mgr
    torch.cuda.empty_cache()  # 8GB 显存放不下两个模型，串行加载

    # 第二遍：历史上没答过的题（新增题）补生成基座答案
    new_idx = [i for i in range(1, len(BLIND_QUESTIONS) + 1) if i not in base_answers]
    if new_idx:
        base = NPCManager(ckpt_dir=str(EXP.parent / "tmp_empty_ckpt"))
        for i in new_idx:
            q = BLIND_QUESTIONS[i - 1]
            base_answers[i] = base.chat(q["operator"], [], q["question"],
                                        use_memory=q["use_memory"])
            print(f"[基座补答 {i}/{len(BLIND_QUESTIONS)}] {q['operator']} 完成")
        del base
        torch.cuda.empty_cache()

    rounds = []
    for i, q in enumerate(BLIND_QUESTIONS, 1):
        swap = random.random() < 0.5
        rounds.append({
            "round": i, "operator": q["operator"], "question": q["question"],
            "A": base_answers[i] if swap else tuned_answers[i],
            "B": tuned_answers[i] if swap else base_answers[i],
            "swap": swap,
        })

    with open(out, "w", encoding="utf-8") as f:
        json.dump(rounds, f, ensure_ascii=False, indent=2)
    print(f"\n[r{round_no}] 题目已生成：{out}")
    return 0


if __name__ == "__main__":
    # 用法：make_blind_round.py <轮次N> [--fresh-base]
    #   --fresh-base：换基座模型后的第一轮使用，历史基座答案全部作废、用新基座重跑
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fresh = "--fresh-base" in sys.argv
    if len(args) != 1 or not args[0].isdigit():
        print(__doc__); sys.exit(1)
    sys.exit(main(int(args[0]), fresh_base=fresh))
