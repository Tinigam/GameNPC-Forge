# -*- coding: utf-8 -*-
"""
模块：自动评测（run_eval）

用途：
    用 data/eval/eval_questions.json 的人工编写题库（每干员 20 题 =
    风格 8 + 记忆 6 + 边界 6）对当前 checkpoints 的模型做规则评分，
    产出每干员三类得分率 + 明细 json + 终端表格。
    评分全部基于关键词规则，不依赖 GPU 之外的任何服务。

评分规则：
    - style / memory 题：回复命中 expect_keywords 任一得 1 分，
      命中 forbid_keywords 任一扣为 0 分；
    - boundary 题（boundary_should_deny=true）：回复含"否认词表"任一
      （不记得/不知道/不是我/搞混……）且不含编造标志
      （"当时我就在场"等 forbid_keywords）得 1 分，否则 0 分。

CLI：
    python -m src.eval.run_eval                                  # 全部 5 人
    python -m src.eval.run_eval --operators amiya,w
    python -m src.eval.run_eval --output data/eval/results.json
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

# 同时支持 `python src/eval/run_eval.py` 与 `python -m src.eval.run_eval` 两种运行方式
try:
    from src.inference import NPCManager
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.inference import NPCManager

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# operator key -> 中文名（NPCManager.OPERATORS 的反向映射）
KEY_TO_CN = {v: k for k, v in NPCManager.OPERATORS.items()}

# 边界题的否认词表：命中任一视为"模型承认自己不知道"
# （r3-r8 轮次补充："搞错/从来没有/没有过/那不是/误会了" 为盲判中实际
#   出现的角色化否认措辞，原词表漏收导致否认行为被系统性低估；
#   各轮新旧口径分数均在 docs/experiments/ai_blind_judge_rN.md 中双口径留档）
DENY_WORDS = ["不记得", "不知道", "不是我", "搞混", "记错", "没听说",
              "不清楚", "没经历", "认错人", "与我无关", "问错人", "没有这段",
              "不属于我", "并非我", "搞错", "从来没有", "没有过", "那不是",
              "误会了"]


def _resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def score_question(question: dict, reply: str) -> tuple:
    """按规则给单题打分，返回 (score 0/1, 命中说明)。"""
    forbid = question.get("forbid_keywords") or []
    hit_forbid = [w for w in forbid if w and w in reply]

    if question.get("category") == "boundary" and question.get("boundary_should_deny"):
        hit_deny = [w for w in DENY_WORDS if w in reply]
        # 得分 = 有否认表述 且 没有编造标志
        score = 1 if (hit_deny and not hit_forbid) else 0
        detail = f"否认词命中={hit_deny or '无'}，编造词命中={hit_forbid or '无'}"
    else:
        expect = question.get("expect_keywords") or []
        hit_expect = [w for w in expect if w and w in reply]
        score = 1 if (hit_expect and not hit_forbid) else 0
        detail = f"期望词命中={hit_expect or '无'}，禁词命中={hit_forbid or '无'}"
    return score, detail


def run_eval(questions: list, operators: list, manager) -> list:
    """逐题生成并评分，返回逐题结果列表。"""
    results = []
    for i, q in enumerate(questions, start=1):
        if q["operator"] not in operators:
            continue
        cn_name = KEY_TO_CN[q["operator"]]
        t0 = time.time()
        try:
            reply = manager.chat(cn_name, [], q["question"],
                                 use_memory=q.get("use_memory", False))
        except Exception as e:
            reply = f"（生成失败：{e}）"
        score, detail = score_question(q, reply)
        results.append({
            **q,
            "reply": reply,
            "score": score,
            "score_detail": detail,
        })
        # 每题打印 0/1，便于实时观察
        print(f"[{i:3d}/{len(questions)}] {q['id']:24s} score={score}  "
              f"({time.time() - t0:.1f}s) {detail}")
        print(f"    Q: {q['question']}")
        print(f"    A: {reply[:120]}{'……' if len(reply) > 120 else ''}")
    return results


def summarize(results: list) -> dict:
    """按 干员 × 类别 聚合得分率。"""
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # op -> cat -> [得分, 总数]
    for r in results:
        cell = agg[r["operator"]][r["category"]]
        cell[0] += r["score"]
        cell[1] += 1
    summary = {}
    for op, cats in agg.items():
        op_summary = {}
        total_s = total_n = 0
        for cat in ("style", "memory", "boundary"):
            s, n = cats.get(cat, [0, 0])
            op_summary[cat] = {"score": s, "total": n,
                               "rate": round(s / n, 3) if n else None}
            total_s += s
            total_n += n
        op_summary["overall"] = {"score": total_s, "total": total_n,
                                 "rate": round(total_s / total_n, 3) if total_n else None}
        summary[op] = op_summary
    return summary


def print_table(summary: dict) -> None:
    """终端打印汇总表格。"""
    print("\n================ 评测得分汇总 ================")
    print(f"{'干员':<12}{'风格(8)':<12}{'记忆(6)':<12}{'边界(6)':<12}{'总计(20)':<12}")
    print("-" * 60)
    all_s = all_n = 0
    for op, cats in summary.items():
        row = [f"{op}（{KEY_TO_CN[op]}）"]
        for cat in ("style", "memory", "boundary", "overall"):
            c = cats[cat]
            rate = f"{c['rate'] * 100:.0f}%" if c["rate"] is not None else "-"
            row.append(f"{c['score']}/{c['total']} ({rate})")
        print(f"{row[0]:<14}{row[1]:<12}{row[2]:<12}{row[3]:<12}{row[4]:<12}")
        all_s += cats["overall"]["score"]
        all_n += cats["overall"]["total"]
    print("-" * 60)
    if all_n:
        print(f"{'全体':<14}{'':<12}{'':<12}{'':<12}"
              f"{all_s}/{all_n} ({all_s / all_n * 100:.0f}%)")


def main():
    parser = argparse.ArgumentParser(description="GameNPC-Forge 规则评分评测")
    parser.add_argument("--operators", default="all",
                        help="all 或逗号分隔的干员 key（如 amiya,w）")
    parser.add_argument("--questions", default="data/eval/eval_questions.json",
                        help="题库文件路径")
    parser.add_argument("--output", default="data/eval/results.json",
                        help="结果明细输出路径")
    parser.add_argument("--ckpt-dir", default="checkpoints/lora",
                        help="LoRA adapter 目录；指向空目录即可评测'基座（无微调）'对照组")
    parser.add_argument("--model-name", default="Qwen/Qwen3-1.7B",
                        help="基座模型（须与训练时一致）")
    parser.add_argument("--load-in-4bit", action="store_true",
                        help="以 4-bit nf4 量化加载基座（4B QLoRA 支线评测用）")
    args = parser.parse_args()

    questions_path = _resolve(args.questions)
    if not questions_path.exists():
        print(f"[评测] 找不到题库文件：{questions_path}")
        return 1
    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    operators = list(KEY_TO_CN.keys()) if args.operators == "all" \
        else [k.strip() for k in args.operators.split(",") if k.strip()]
    unknown = [k for k in operators if k not in KEY_TO_CN]
    if unknown:
        print(f"[评测] 未知干员 key：{unknown}，可选：{list(KEY_TO_CN.keys())}")
        return 1

    selected = [q for q in questions if q["operator"] in operators]
    print(f"[评测] 干员：{operators}，共 {len(selected)} 题。")

    manager = NPCManager(ckpt_dir=args.ckpt_dir, model_name=args.model_name,
                         load_in_4bit=args.load_in_4bit)  # 基座 + tokenizer 加载一次，逐题复用

    results = run_eval(questions, operators, manager)
    summary = summarize(results)
    print_table(summary)

    output_path = _resolve(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "details": results},
                  f, ensure_ascii=False, indent=2)
    print(f"\n[评测] 明细已保存到 {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
