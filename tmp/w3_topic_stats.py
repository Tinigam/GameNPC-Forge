# -*- coding: utf-8 -*-
"""W3 能天使数据治理前后对比统计：关键词浓度 + 重复率。

对比 tmp/w3_backup/（治理前快照）与 data/processed/by_operator/（治理后）。
口径：关键词命中 = 出现在 prompt 或 response/chosen 文本中；
重复率 = 同一 response（SFT）/ chosen（DPO）文本出现 >2 次的样本数占比。

用法：PYTHONIOENCODING=utf-8 ./.venv/Scripts/python tmp/w3_topic_stats.py
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OLD = ROOT / "tmp" / "w3_backup"
NEW = ROOT / "data" / "processed" / "by_operator"

TOPICS = ["老板", "德克萨斯", "苹果派", "莫斯提马", "光环", "拉特兰", "快递"]


def load(dirpath, name):
    path = dirpath / name
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def sft_stats(recs):
    n = len(recs)
    c = Counter(r["response"] for r in recs)
    over = sum(v for v in c.values() if v > 2)
    topics = {k: sum(1 for r in recs if k in r["prompt"] or k in r["response"])
              for k in TOPICS}
    return n, over, topics


def dpo_stats(recs):
    n = len(recs)
    c = Counter(r["chosen"] for r in recs)
    over = sum(v for v in c.values() if v > 2)
    return n, over


def fmt_row(label, old, new):
    return f"| {label} | {old} | {new} |"


print("## SFT（train+val 合并，能天使）\n")
print("| 指标 | 治理前 | 治理后 |")
print("|---|---|---|")
o = sft_stats(load(OLD, "sft_exusiai_train.jsonl") + load(OLD, "sft_exusiai_val.jsonl"))
w = sft_stats(load(NEW, "sft_exusiai_train.jsonl") + load(NEW, "sft_exusiai_val.jsonl"))
print(fmt_row("总条数", o[0], w[0]))
print(fmt_row("response 出现>2次的样本数", o[1], w[1]))
for k in TOPICS:
    print(fmt_row(f"{k} 命中（占比）",
                  f"{o[2][k]}（{o[2][k]/o[0]*100:.1f}%）",
                  f"{w[2][k]}（{w[2][k]/w[0]*100:.1f}%）"))

# train 单集优先话题（盲判直接相关）
print("\n## SFT train 单集优先话题命中\n")
print("| 话题 | 治理前 | 治理后 |")
print("|---|---|---|")
ot = load(OLD, "sft_exusiai_train.jsonl")
wt = load(NEW, "sft_exusiai_train.jsonl")
for k in ["莫斯提马", "光环", "拉特兰", "快递"]:
    o_n = sum(1 for r in ot if k in r["prompt"] or k in r["response"])
    w_n = sum(1 for r in wt if k in r["prompt"] or k in r["response"])
    print(fmt_row(k, o_n, w_n))

print("\n## DPO（train+val 合并，能天使）\n")
print("| 指标 | 治理前 | 治理后 |")
print("|---|---|---|")
od = dpo_stats(load(OLD, "dpo_exusiai_train.jsonl") + load(OLD, "dpo_exusiai_val.jsonl"))
wd = dpo_stats(load(NEW, "dpo_exusiai_train.jsonl") + load(NEW, "dpo_exusiai_val.jsonl"))
print(fmt_row("总对数", od[0], wd[0]))
print(fmt_row("chosen 出现>2次的对数", od[1], wd[1]))

# 边界覆盖
print("\n## 边界覆盖（整合运动 / 反转类，SFT train+val）\n")
print("| 类别 | 治理前 | 治理后 |")
print("|---|---|---|")
o_all = load(OLD, "sft_exusiai_train.jsonl") + load(OLD, "sft_exusiai_val.jsonl")
w_all = load(NEW, "sft_exusiai_train.jsonl") + load(NEW, "sft_exusiai_val.jsonl")
for label, pred in [
    ("整合运动前提", lambda r: "整合运动" in r["prompt"]),
    ("反转类（否认不送快递）", lambda r: any(x in r["prompt"] for x in ("不送快递", "不干快递员", "改行"))),
]:
    print(fmt_row(label, sum(1 for r in o_all if pred(r)),
                  sum(1 for r in w_all if pred(r))))

# 否认收尾多样性（SFT 边界否认类样本的不同收尾数）
def denial_closers(recs):
    closers = set()
    for r in recs:
        resp = r["response"]
        if any(x in resp for x in ("记错", "搞混", "认错", "不是我", "没有")):
            closers.add(resp[-10:])
    return len(closers)

print(fmt_row("边界否认 response 不同收尾数（末10字）",
              denial_closers(o_all), denial_closers(w_all)))
