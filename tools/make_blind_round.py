# -*- coding: utf-8 -*-
"""
AI 盲判逐轮出题：基座答案从历史轮次存档中复用（基座模型不变，
答过的题永不重跑），微调答案用当前 checkpoint 生成，重新乱序。

不改动历史轮次文件（r1 仍在网站上挂着），产出 docs/experiments/blind_rounds_r{N}.json。

题集（阶段二扩容后）：
    v1  老 25 题（冻结，tools/questions_v1.py），历史轮次全部用它
    v2  新 25 题（tools/questions_v2.py：多轮/记忆/出戏诱导/审题/边界五类）
    all v1+v2 共 50 题（阶段二主协议）
k 采样多数决（阶段二抗噪声，r18 证实单采样盲判噪声 ±5 题）：
    --samples 3 时每题生成 3 条微调答案，全部写入 tuned_samples 字段
    （A/B 字段仍放第 1 条，向后兼容），判词按 3 条多数表现定干净/脏。

用法：
    .venv/Scripts/python tools/make_blind_round.py 3              # v1 题集，约 5 分钟
    .venv/Scripts/python tools/make_blind_round.py 19 --q all --samples 3 --4b8bit
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
EXP = ROOT / "docs" / "experiments"

from tools.questions_v1 import BLIND_QUESTIONS_V1
from tools.questions_v2 import BLIND_QUESTIONS_V2
from src.inference import NPCManager

QSETS = {"v1": BLIND_QUESTIONS_V1, "v2": BLIND_QUESTIONS_V2,
         "all": BLIND_QUESTIONS_V1 + BLIND_QUESTIONS_V2}


def harvest_base_answers(qset: str) -> dict:
    """从同题集的历史轮次文件中收集基座答案（swap=True 时 A=基座，False 时 B=基座）。

    按题集过滤并做位置映射：不同题集的题目按位置编号会撞车（v2#1 ≠ v1#1）。
    老文件没有 qset 字段，一律视为 v1。--q all 时 v1 题占 1-25、v2 题占
    26-50，因此 v2 存档的 round 号要 +25 才能对上 all 题集的位置。
    """
    base_answers = {}
    for path in sorted(EXP.glob("blind_rounds*.json")):
        for r in json.loads(path.read_text(encoding="utf-8")):
            file_qset = r.get("qset", "v1")
            pos = None
            if qset == "all":
                if file_qset in ("v1", "all"):
                    # all 存档（r19 起）题号与 all 题集位置一致，直接可用
                    pos = r["round"]
                elif file_qset == "v2":
                    pos = r["round"] + len(BLIND_QUESTIONS_V1)
            elif file_qset == qset:
                pos = r["round"]
            if pos is None:
                continue
            base_answers.setdefault(pos, r["A"] if r["swap"] else r["B"])
    return base_answers


def main(round_no: int, fresh_base: bool = False,
         model_name: str = "Qwen/Qwen3-1.7B", load_in_4bit: bool = False,
         load_in_8bit: bool = False, ckpt_dir: str = "checkpoints/lora",
         qset: str = "v1", samples: int = 1, ops: set | None = None):
    questions = QSETS[qset]
    # --ops 消融过滤：只生成指定干员的题，但保留原题号（与历史轮次按题号配对）
    indexed = [(i, q) for i, q in enumerate(questions, 1)
               if ops is None or q["operator"] in ops]
    out = EXP / f"blind_rounds_r{round_no}.json"
    if out.exists():
        print(f"{out} 已存在，为避免覆盖历史存档请先手动删除。"); return 1

    # fresh_base=True（换基座后的第一轮）：历史基座答案是旧模型的，全部作废重跑
    base_answers = {} if fresh_base else harvest_base_answers(qset)
    print(f"[r{round_no}] 题集={qset}（{len(indexed)}/{len(questions)} 题"
          + (f"，仅 {sorted(ops)}" if ops else "") + f"）采样={samples}，"
          f"已复用 {len(base_answers)} 道历史基座答案"
          + ("（--fresh-base：换基座，全部重新生成）" if fresh_base else ""))

    import torch

    def ask(mgr, q):
        """透传题目的可选字段：多轮 history、形态 form、记忆开关。"""
        return mgr.chat(q["operator"], q.get("history", []), q["question"],
                        use_memory=q["use_memory"], form=q.get("form"))

    # 第一遍：当前 checkpoint 生成全部题目的微调答案（k 采样）
    mgr = NPCManager(model_name=model_name, ckpt_dir=ckpt_dir, load_in_4bit=load_in_4bit,
                     load_in_8bit=load_in_8bit)
    tuned_samples = {}
    for n, (i, q) in enumerate(indexed, 1):
        tuned_samples[i] = [ask(mgr, q) for _ in range(samples)]
        print(f"[微调 {n}/{len(indexed)}] 题{i} {q['operator']} ×{samples} 完成")
    del mgr
    torch.cuda.empty_cache()  # 8GB 显存放不下两个模型，串行加载

    # 第二遍：历史上没答过的题（新增题）补生成基座答案（基座只答 1 条，
    # 干净/脏判定只针对微调侧，基座答案的采样噪声不影响指标）
    new_idx = [i for i, q in indexed if i not in base_answers]
    if new_idx:
        base = NPCManager(model_name=model_name, load_in_4bit=load_in_4bit,
                          load_in_8bit=load_in_8bit,
                          ckpt_dir=str(EXP.parent / "tmp_empty_ckpt"))
        for i in new_idx:
            base_answers[i] = ask(base, questions[i - 1])
            print(f"[基座补答 {i}/{len(indexed)}] 题{i} {questions[i - 1]['operator']} 完成")
        del base
        torch.cuda.empty_cache()

    rounds = []
    for i, q in indexed:
        swap = random.random() < 0.5
        entry = {
            "round": i, "qset": qset, "operator": q["operator"],
            "question": q["question"],
            "A": base_answers[i] if swap else tuned_samples[i][0],
            "B": tuned_samples[i][0] if swap else base_answers[i],
            "swap": swap,
        }
        if "history" in q:
            entry["history"] = q["history"]  # 多轮题留档，判词时可见上下文
        if samples > 1:
            # k 采样全量留档（乱序归属不变：tuned_samples 永远是微调侧）
            entry["tuned_samples"] = tuned_samples[i]
        rounds.append(entry)

    with open(out, "w", encoding="utf-8") as f:
        json.dump(rounds, f, ensure_ascii=False, indent=2)
    print(f"\n[r{round_no}] 题目已生成：{out}")
    return 0


if __name__ == "__main__":
    # 用法：make_blind_round.py <轮次N> [--q v1|v2|all] [--samples K] [--fresh-base] [--4b | --4b8bit]
    #   --q：题集（默认 v1 老 25 题，v2 新 25 题，all 共 50 题）
    #   --samples K：每题微调答案采样 K 条（默认 1；阶段二主协议为 3，多数决）
    #   --fresh-base：换基座模型后的第一轮使用，历史基座答案全部作废、用新基座重跑
    #   --4b：评测 4B QLoRA 支线（Qwen3-4B-Instruct-2507 + 4bit + checkpoints/lora_4b）
    #   --4b8bit：8-bit 对照实验（基座 int8 加载 + checkpoints/lora_4b_8bit 混合目录）
    # --q/--samples/--ckpt 带值，解析位置参数时须连值一起跳过
    args, skip_next = [], False
    for a in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if a in ("--q", "--samples", "--ckpt", "--ops"):
            skip_next = True
            continue
        if not a.startswith("--"):
            args.append(a)
    fresh = "--fresh-base" in sys.argv
    use_4b = "--4b" in sys.argv
    use_4b8bit = "--4b8bit" in sys.argv
    qset = "v1"
    samples = 1
    if "--q" in sys.argv:
        qset = sys.argv[sys.argv.index("--q") + 1]
        if qset not in QSETS:
            print(f"未知题集 {qset!r}，可选：{list(QSETS)}"); sys.exit(1)
    if "--samples" in sys.argv:
        samples = int(sys.argv[sys.argv.index("--samples") + 1])
        if samples < 1:
            print("--samples 必须 >= 1"); sys.exit(1)
    if len(args) != 1 or not args[0].isdigit():
        print(__doc__); sys.exit(1)
    kw = {}
    if "--ckpt" in sys.argv:
        # 自定义 LoRA 目录（消融实验用），基座固定 4B int8
        kw = dict(model_name="Qwen/Qwen3-4B-Instruct-2507", load_in_8bit=True,
                  ckpt_dir=sys.argv[sys.argv.index("--ckpt") + 1])
    elif use_4b:
        kw = dict(model_name="Qwen/Qwen3-4B-Instruct-2507", load_in_4bit=True,
                  ckpt_dir="checkpoints/lora_4b")
    elif use_4b8bit:
        kw = dict(model_name="Qwen/Qwen3-4B-Instruct-2507", load_in_8bit=True,
                  ckpt_dir="checkpoints/lora_4b_8bit")
    if "--ops" in sys.argv:
        # 消融过滤：只为指定干员出题（干员名以题集中的中文名为准，逗号分隔）
        kw["ops"] = set(sys.argv[sys.argv.index("--ops") + 1].split(","))
    sys.exit(main(int(args[0]), fresh_base=fresh, qset=qset, samples=samples, **kw))
