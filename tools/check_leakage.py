# -*- coding: utf-8 -*-
"""
训练/评测泄漏检查：盲测题与 SFT 训练集之间的 n-gram 重叠分析。

盲测题（v1 老 25 题 + v2 新 25 题）是评测题，如果它们的
文本大量出现在 SFT 训练样本里，盲测分数就被污染了（模型可能在"背题"）。
本脚本计算每道盲测题与全部 SFT 训练样本（prompt+response）之间的
字符级 n-gram 最长公共子串，输出重叠报告。

判定口径（保守）：
    - 最长公共子串 <= 12 字：正常（角色名、高频套话不可避免）
    - 13-20 字：可疑，人工复核
    - > 20 字：疑似泄漏，应把该题从盲测池移除或确认是巧合

用法：.venv/Scripts/python tools/check_leakage.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.questions_v1 import BLIND_QUESTIONS_V1
from tools.questions_v2 import BLIND_QUESTIONS_V2

# v1+v2 全量 50 题；v2 题号从 26 起（与 questions_v2.py 注释一致）
ALL_QUESTIONS = [(i + 1, q) for i, q in enumerate(BLIND_QUESTIONS_V1)] + \
                [(i + 26, q) for i, q in enumerate(BLIND_QUESTIONS_V2)]

SFT_DIR = ROOT / "data" / "processed" / "by_operator"


def load_train_texts() -> list:
    """加载全部 SFT 训练样本文本（prompt + response）。"""
    texts = []
    for path in sorted(SFT_DIR.glob("sft_*_train.jsonl")):
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            texts.append(d.get("prompt", ""))
            texts.append(d.get("response", ""))
    return texts


def longest_common_substring(a: str, b: str) -> int:
    """a 与 b 的最长公共子串长度（DP，O(len_a * len_b)，文本短够用）。"""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    best = 0
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def main() -> int:
    train_texts = load_train_texts()
    print(f"[泄漏检查] SFT 训练文本 {len(train_texts)} 段，盲测题 {len(ALL_QUESTIONS)} 道（v1+v2）\n")

    worst_overall = 0
    flagged = []
    for i, q in ALL_QUESTIONS:
        question = q["question"]
        best = 0
        best_text = ""
        for t in train_texts:
            n = longest_common_substring(question, t)
            if n > best:
                best, best_text = n, t
        worst_overall = max(worst_overall, best)
        tag = "OK" if best <= 12 else ("可疑" if best <= 20 else "疑似泄漏")
        if best > 12:
            flagged.append((i, q["operator"], question, best, best_text, tag))
        print(f"  第 {i:2d} 题（{q['operator']}）最长公共子串 {best:3d} 字  [{tag}]")

    print(f"\n[汇总] 全局最长重叠 {worst_overall} 字；标记 {len(flagged)} 题")
    for i, op, question, n, t, tag in flagged:
        print(f"  [{tag}] 第 {i} 题（{op}）{n} 字")
        print(f"    题：{question}")
        print(f"    训练文本：{t[:80]}...")
    return 1 if any(f[5] == "疑似泄漏" for f in flagged) else 0


if __name__ == "__main__":
    sys.exit(main())
