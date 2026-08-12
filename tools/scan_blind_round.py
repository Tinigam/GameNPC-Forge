# -*- coding: utf-8 -*-
"""
盲判辅助扫描器：对 blind_rounds_rN.json 的 A/B 回复做已知失败模式的正则初筛。
不替代人工/AI 判词，只负责把"嫌疑犯"标出来加速判词。

扫描模式（与历轮判词中确认的系统错误一一对应）：
    meta      元叙述出戏：主线X-X、关卡id、"那是主线的一部分"
    self_name 自称名字/称呼错乱：回复里叫出自己的干员名、"XX博士"（把自己安给博士）
    fabricate 边界题顺杆爬的迹象（仅提示，需人工确认）

用法：.venv/Scripts/python tools/scan_blind_round.py 3
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
EXP = ROOT / "docs" / "experiments"

# 元叙述出戏（与 build_dataset 校验同款正则 + 口语变体）
META_PAT = re.compile(r"主线\s*\d|主线任务|那是主线的一部分|act\d+d?\d*|side\s*\d|story_\w+|密录")

# 已知干员名（自称检测用：回复中称呼自己=嫌疑）
OP_NAMES = ["阿米娅", "凯尔希", "银灰", "能天使"]
# W 是单字母，"W"在文本中难以可靠匹配，单独处理
W_SELF_PAT = re.compile(r"[「\"“]?W[，,]")

# "XX博士"错称：博士前面贴了任何名字都是嫌疑（正确用法是单独的"博士"）
WRONG_DOCTOR_PAT = re.compile(r"[一-龥]{2,4}博士")


def scan(round_no: int):
    path = EXP / f"blind_rounds_r{round_no}.json"
    if not path.exists():
        print(f"找不到 {path}"); return 1
    rounds = json.loads(path.read_text(encoding="utf-8"))

    n_flag = 0
    for r in rounds:
        flags = []
        # k 采样轮次（tuned_samples）逐条扫描：S1 即 A/B 里那一条（已扫），
        # S2/S3 是多数决用的补充采样，全部属于微调侧
        sides = [("A", r["A"]), ("B", r["B"])]
        sides += [(f"S{k}", t) for k, t in enumerate(r.get("tuned_samples", []), 1) if k > 1]
        for side, text in sides:
            hits = []
            if META_PAT.search(text):
                hits.append(f"meta:{META_PAT.search(text).group(0)}")
            if r["operator"] != "W" and r["operator"] in text:
                # 回复中出现自己的名字（如"能天使啊"），疑似称呼错乱
                hits.append(f"self_name:{r['operator']}")
            if r["operator"] == "W" and W_SELF_PAT.search(text):
                hits.append("self_name:W")
            for m in WRONG_DOCTOR_PAT.finditer(text):
                hits.append(f"wrong_doctor:{m.group(0)}")
            if hits:
                flags.append(f"{side}[{'; '.join(hits)}]")
        if flags:
            n_flag += 1
            print(f"第 {r['round']:2d} 题（{r['operator']}）{' | '.join(flags)}")

    print(f"\n[扫描] {len(rounds)} 题中 {n_flag} 题有嫌疑标记（判词时重点核查；"
          f"正则有误报可能，以人工/AI 判词为准）")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        print(__doc__); sys.exit(1)
    sys.exit(scan(int(sys.argv[1])))
