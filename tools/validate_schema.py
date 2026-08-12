# -*- coding: utf-8 -*-
"""
数据 schema 校验器：四类数据文件的结构与字段类型体检。

与 data/validate_dataset.py 的分工：那个脚本管"训练集内容正确性"
（元叙述泄漏、chosen==rejected 等），本脚本管"结构/类型契约"——
字段齐不齐、类型对不对、有没有完全重复行，并覆盖训练集之外的三类
数据（记忆卡片 / 解析后干员 / 盲测轮次）。

校验范围：
    1. SFT/DPO jsonl（data/processed/by_operator/）
       - 逐行 JSON 可解析；
       - 必填字段存在且为 str：SFT = system/prompt/response，
         DPO = system/prompt/chosen/rejected（可选 history 等额外字段放行）；
       - prompt/response/chosen/rejected 非空（system 允许空字符串）；
       - 无完全重复行（SFT 按 prompt+response 哈希，DPO 按 prompt+chosen+rejected）。
    2. 记忆卡片（data/memories/{key}_memories.json）
       - 顶层 dict 含 cards 列表（兼容裸列表，与 memory_store 约定一致）；
       - 卡片必填字段齐全、emotional_intensity 为 1-5 的 int；
       - memory_summary 超过 200 字只警告不算错误（历史数据上限 100 字，
         阈值留一倍余量，防止润色时轻微超标卡住流程）。
    3. 解析后干员（data/raw/operators/*_parsed.json）
       - 必填字段齐全，voice_lines 为字符串列表。
    4. 盲测轮次（docs/experiments/blind_rounds*.json）
       - 必填字段齐全，round 为 int、swap 为 bool
         （qset/history/tuned_samples 为可选字段，出现时不做强校验）。

用法：./.venv/Scripts/python tools/validate_schema.py
退出码：0 = 全部通过（可有警告）；1 = 存在硬错误。
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SFT_DIR = ROOT / "data" / "processed" / "by_operator"
MEM_DIR = ROOT / "data" / "memories"
PARSED_DIR = ROOT / "data" / "raw" / "operators"
EXP_DIR = ROOT / "docs" / "experiments"

# 各类文件的必填字段（额外字段一律放行，向前兼容）
SFT_FIELDS = ["system", "prompt", "response"]
DPO_FIELDS = ["system", "prompt", "chosen", "rejected"]
CARD_FIELDS = ["event_id", "event_name", "memory_summary", "emotional_tags",
               "related_people", "key_quotes", "impact_on_character",
               "emotional_intensity", "source_count"]
PARSED_FIELDS = ["name", "codename", "persona", "mood", "profession",
                 "faction", "voice_lines", "topics", "voice_line_count"]
ROUND_FIELDS = ["round", "operator", "question", "A", "B", "swap"]

# 记忆摘要长度警告阈值（现状最大 100 字，留一倍余量；超过只警告）
SUMMARY_WARN_LEN = 200


class Reporter:
    """分文件收集错误/警告，统一打印。"""

    def __init__(self):
        self.errors = 0
        self.warnings = 0

    def check_file(self, path: Path, problems: list):
        """problems: (级别, 行号或None, 描述) 三元组列表；空列表 = OK。"""
        rel = path.relative_to(ROOT)
        if not problems:
            print(f"  [OK] {rel}")
            return
        print(f"  [!!] {rel}")
        for level, line_no, msg in problems:
            where = f"第 {line_no} 行" if line_no is not None else "整体"
            print(f"       [{level}] {where}：{msg}")
            if level == "错误":
                self.errors += 1
            else:
                self.warnings += 1


def _err(msg, line_no=None):
    return ("错误", line_no, msg)


def _warn(msg, line_no=None):
    return ("警告", line_no, msg)


def check_jsonl(path: Path, required: list, nonempty: list, dup_keys: list) -> list:
    """校验单个 jsonl 文件：逐行解析、字段/类型/非空、重复行。"""
    problems = []
    seen = set()
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError as e:
                problems.append(_err(f"JSON 解析失败：{e}", i))
                continue
            if not isinstance(d, dict):
                problems.append(_err("行不是 JSON 对象", i))
                continue
            for k in required:
                if k not in d:
                    problems.append(_err(f"缺必填字段 {k}", i))
                elif not isinstance(d[k], str):
                    problems.append(_err(f"字段 {k} 应为 str，实际 {type(d[k]).__name__}", i))
            for k in nonempty:
                if isinstance(d.get(k), str) and not d[k].strip():
                    problems.append(_err(f"字段 {k} 为空", i))
            # 完全重复行检测：按指定字段拼接哈希
            if all(k in d for k in dup_keys):
                h = hashlib.sha256(
                    "␟".join(str(d[k]) for k in dup_keys).encode("utf-8")).hexdigest()
                if h in seen:
                    problems.append(_err(f"完全重复行（与之前某行 {'+'.join(dup_keys)} 相同）", i))
                seen.add(h)
    return problems


def check_jsonl_dir(rep: Reporter):
    """SFT/DPO 全部 jsonl。"""
    print("\n[1/4] SFT/DPO 训练数据（data/processed/by_operator/）")
    files = sorted(SFT_DIR.glob("*.jsonl"))
    if not files:
        print("  （目录为空或不存在——数据可由 data/build_dataset.py 重新生成，跳过）")
        return
    for path in files:
        is_dpo = path.name.startswith("dpo_")
        required = DPO_FIELDS if is_dpo else SFT_FIELDS
        nonempty = ["prompt", "chosen", "rejected"] if is_dpo else ["prompt", "response"]
        dup_keys = ["prompt", "chosen", "rejected"] if is_dpo else ["prompt", "response"]
        rep.check_file(path, check_jsonl(path, required, nonempty, dup_keys))


def check_memories(rep: Reporter):
    """记忆卡片：字段、情感强度区间、摘要长度（超长只警告）。"""
    print("\n[2/4] 记忆卡片（data/memories/）")
    files = sorted(MEM_DIR.glob("*_memories.json"))
    if not files:
        print("  （目录为空或不存在——数据可由 src/memory/memory_builder.py 重新生成，跳过）")
        return
    for path in files:
        problems = []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            rep.check_file(path, [_err(f"JSON 解析失败：{e}")])
            continue
        # 兼容两种顶层结构：{"cards": [...]} 或裸列表（build_indices 同样兼容）
        cards = data.get("cards") if isinstance(data, dict) else data
        if not isinstance(cards, list):
            rep.check_file(path, [_err("顶层既不是含 cards 的 dict 也不是列表")])
            continue
        for j, c in enumerate(cards, 1):
            if not isinstance(c, dict):
                problems.append(_err(f"卡片不是 JSON 对象（实际 {type(c).__name__}）", j))
                continue
            for k in CARD_FIELDS:
                if k not in c:
                    problems.append(_err(f"卡片缺字段 {k}", j))
            ei = c.get("emotional_intensity")
            if "emotional_intensity" in c and (not isinstance(ei, int) or not 1 <= ei <= 5):
                problems.append(_err(f"emotional_intensity 应为 1-5 的 int，实际 {ei!r}", j))
            for k in ("emotional_tags", "related_people", "key_quotes"):
                if k in c and not isinstance(c[k], list):
                    problems.append(_err(f"字段 {k} 应为 list，实际 {type(c[k]).__name__}", j))
            ms = c.get("memory_summary", "")
            if isinstance(ms, str) and len(ms) > SUMMARY_WARN_LEN:
                problems.append(_warn(f"memory_summary {len(ms)} 字，超 {SUMMARY_WARN_LEN} 字阈值", j))
        rep.check_file(path, problems)


def check_parsed(rep: Reporter):
    """解析后干员档案：字段齐、voice_lines 为字符串列表。"""
    print("\n[3/4] 解析后干员档案（data/raw/operators/*_parsed.json）")
    files = sorted(PARSED_DIR.glob("*_parsed.json"))
    if not files:
        print("  （无 _parsed.json——可由 src/crawler/operator_parser.py 重新生成，跳过）")
        return
    for path in files:
        problems = []
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            rep.check_file(path, [_err(f"JSON 解析失败：{e}")])
            continue
        for k in PARSED_FIELDS:
            if k not in d:
                problems.append(_err(f"缺必填字段 {k}"))
        vl = d.get("voice_lines")
        if "voice_lines" in d:
            if not isinstance(vl, list) or not all(isinstance(s, str) for s in vl):
                problems.append(_err("voice_lines 应为字符串列表"))
        rep.check_file(path, problems)


def check_blind_rounds(rep: Reporter):
    """盲测轮次：字段齐、round 为 int、swap 为 bool。"""
    print("\n[4/4] 盲测轮次（docs/experiments/blind_rounds*.json）")
    files = sorted(EXP_DIR.glob("blind_rounds*.json"))
    if not files:
        print("  （无盲测轮次文件，跳过）")
        return
    for path in files:
        problems = []
        try:
            arr = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            rep.check_file(path, [_err(f"JSON 解析失败：{e}")])
            continue
        if not isinstance(arr, list):
            rep.check_file(path, [_err("顶层应为 JSON 数组")])
            continue
        for j, r in enumerate(arr, 1):
            if not isinstance(r, dict):
                problems.append(_err(f"元素不是 JSON 对象", j))
                continue
            for k in ROUND_FIELDS:
                if k not in r:
                    problems.append(_err(f"缺必填字段 {k}", j))
            # bool 是 int 的子类，需先排除，避免 swap 的 True 被当成合法 round
            if "round" in r and (isinstance(r["round"], bool) or not isinstance(r["round"], int)):
                problems.append(_err(f"round 应为 int，实际 {type(r['round']).__name__}", j))
            if "swap" in r and not isinstance(r["swap"], bool):
                problems.append(_err(f"swap 应为 bool，实际 {type(r['swap']).__name__}", j))
        rep.check_file(path, problems)


def main() -> int:
    rep = Reporter()
    check_jsonl_dir(rep)
    check_memories(rep)
    check_parsed(rep)
    check_blind_rounds(rep)
    print(f"\n[汇总] 硬错误 {rep.errors} 处，警告 {rep.warnings} 处")
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main())
