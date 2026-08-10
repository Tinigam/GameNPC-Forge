# -*- coding: utf-8 -*-
"""
模块 11：剧情对话提取器
================================

从 ark-text-extractor 的输出（ArknightsGameData 剧情文本的结构化结果）中，
提取目标干员（含异格别名）的全部剧情对话，供后续补充训练语料使用。

输入目录结构（递归共 3600+ 个 .jsonl，同名 .txt 阅读版忽略）：
    ark-text-extractor/output/all/obt/main/level_main_06-15_end.jsonl
    ark-text-extractor/output/all/obt/memory/story_12fce_1_1.jsonl
    ark-text-extractor/output/all/activities/act38d1/.../*.jsonl
每行一个事件 JSON：
    {"chapter": {...}, "stage": {"id": "obt/main/level_main_06-15_end", ...},
     "event": {"kind": "dialogue", "speaker": "霜星", "text": "碎了......吗。", ...}}
event.kind 有 overview/metadata/dialogue/narration/choice/branch 等，
只用 dialogue（干员台词）与 narration（旁白，仅用于上下文）。

speaker 匹配依据 data/operator_aliases.json（canonical_name -> speaker 名列表），
精确匹配；异格/化名（如 W 的"维什戴尔"、银灰的"恩希欧迪斯"）归入 canonical_name，
form 字段记录实际匹配到的原始 speaker。

输出 data/story_dialogues/{canonical_name}.jsonl，每行：
    {"source_file": "obt/main/level_main_06-15_end",   # stage.id
     "category": "主线",          # main→主线 / activities→活动 / memory→密录 / 其余原样
     "speaker_original": "维什戴尔",
     "form": "维什戴尔",
     "text": "...",
     "context_before": ["霜星: ...", "旁白: ...", ...],  # 同文件内前 3 条
     "context_after": ["..."]}                           # 同文件内后 1 条

运行方式（argparse 默认值即下述路径，直接可跑）：
    python -m src.crawler.story_dialogue_extractor \
        --input ark-text-extractor/output/all \
        --aliases data/operator_aliases.json \
        --output-dir data/story_dialogues
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# 项目根目录 = 本文件向上三级（src/crawler/story_dialogue_extractor.py -> 项目根）
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 类别映射：路径中 obt/ 之后的类别段（或顶层段）-> 中文类别名。
# main→主线、activities→活动、memory→密录，其余（record/rogue/guide 等）原样保留。
CATEGORY_MAP = {"main": "主线", "activities": "活动", "memory": "密录"}

# 上下文窗口：命中对话前取 3 条、后取 1 条（dialogue/narration 都算）
CONTEXT_BEFORE = 3
CONTEXT_AFTER = 1

# 过滤规则①：去除首尾空白后不足该字数的台词丢弃（信息量太低）
MIN_TEXT_LEN = 5
# 过滤规则②：纯标点（"......""——"等）或纯语气词（"嗯。""啊"）丢弃。
# 这类"台词"没有语义内容，留着只会污染语料。
PURE_PUNCT_RE = re.compile(r"^[。？！…—\-–\s.,!?~・、·…'\"''""《》〈〉]*$")
FILLER_WORDS = {"嗯", "啊", "哦", "呃", "欸", "哎", "唉", "唔", "呼", "哈", "哼"}


class StoryDialogueExtractor:
    """从 ark-text-extractor 输出中提取指定干员的剧情对话。

    用法示例：
        extractor = StoryDialogueExtractor("data/operator_aliases.json")
        extractor.extract_all("ark-text-extractor/output/all",
                              "data/story_dialogues")
    """

    def __init__(self, aliases_path: str | Path):
        """加载别名表，建立 speaker 原名 -> canonical_name 的精确匹配索引。"""
        aliases_path = Path(aliases_path)
        if not aliases_path.exists():
            raise FileNotFoundError(f"别名表不存在：{aliases_path}")
        with open(aliases_path, encoding="utf-8") as f:
            aliases = json.load(f)
        # 跳过 "_comment" 等说明性字段（值不是列表的条目）
        self.speaker_to_canonical: dict[str, str] = {}
        for canonical, names in aliases.items():
            if not isinstance(names, list):
                continue
            for name in names:
                if name in self.speaker_to_canonical:
                    print(f"[警告] speaker '{name}' 同时出现在 "
                          f"'{self.speaker_to_canonical[name]}' 与 '{canonical}' "
                          "的别名中，以先出现者为准")
                    continue
                self.speaker_to_canonical[name] = canonical
        self.canonical_names = sorted({
            c for c in aliases if isinstance(aliases[c], list)})
        print(f"[信息] 别名表加载完成：{len(self.canonical_names)} 位干员，"
              f"{len(self.speaker_to_canonical)} 个 speaker 名")

    # ------------------------------------------------------------------
    # 单文件解析
    # ------------------------------------------------------------------

    @staticmethod
    def _category_of(rel_path: Path) -> str:
        """从相对路径推导剧情类别。

        obt/main/... -> 主线；activities/... -> 活动；obt/memory/... -> 密录；
        其余类别段（record / rogue / guide 等）原样返回。
        """
        parts = rel_path.parts
        seg = parts[1] if parts[0] == "obt" and len(parts) > 1 else parts[0]
        return CATEGORY_MAP.get(seg, seg)

    def _parse_file(self, path: Path) -> tuple[list[dict], int]:
        """把一个 jsonl 解析为有序事件序列 [(kind, speaker, text), ...]。

        只保留 dialogue 与 narration；返回 (事件列表, 解析失败行数)。
        JSON 行损坏时跳过该行并计数，不让单个坏文件中断整个流程。
        """
        events, bad_lines = [], 0
        try:
            with open(path, encoding="utf-8") as f:
                lines = f.readlines()
        except (OSError, UnicodeDecodeError) as exc:
            print(f"  [警告] 文件读取失败，已跳过：{path}（{exc}）")
            return events, -1  # -1 标记整个文件读取失败
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                event = data["event"]
                kind = event["kind"]
            except (json.JSONDecodeError, KeyError, TypeError):
                bad_lines += 1
                continue
            if kind == "dialogue":
                events.append({
                    "kind": "dialogue",
                    "speaker": event.get("speaker", ""),
                    "text": event.get("text", ""),
                })
            elif kind == "narration":
                events.append({
                    "kind": "narration",
                    "speaker": "",
                    "text": event.get("text", ""),
                })
            # overview/metadata/choice/branch 等其余 kind 不参与
        return events, bad_lines

    # ------------------------------------------------------------------
    # 过滤与上下文
    # ------------------------------------------------------------------

    @staticmethod
    def _is_valid_text(text: str) -> bool:
        """台词过滤：去空白后 <5 字、纯标点、纯语气词的丢弃。"""
        text = text.strip()
        if len(text) < MIN_TEXT_LEN:
            return False
        if PURE_PUNCT_RE.match(text):
            return False
        # 去掉所有标点后只剩语气词（如"嗯。"->"嗯"）也丢弃
        core = PURE_PUNCT_RE.sub("", text)
        if core in FILLER_WORDS:
            return False
        return True

    @staticmethod
    def _format_context(event: dict) -> str:
        """把一条上下文事件格式化为 "speaker: text" / "旁白: text"。"""
        if event["kind"] == "narration":
            return f"旁白: {event['text']}"
        return f"{event['speaker']}: {event['text']}"

    # ------------------------------------------------------------------
    # 主流程
    # ------------------------------------------------------------------

    def extract_all(self, input_dir: str | Path,
                    output_dir: str | Path) -> dict:
        """遍历输入目录全部 jsonl，提取目标干员对话并写盘，返回统计信息。"""
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        if not input_dir.exists():
            raise FileNotFoundError(f"输入目录不存在：{input_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)

        # 递归收集 jsonl，跳过 tmp_ 开头的测试文件；排序保证结果可复现
        jsonl_files = sorted(
            p for p in input_dir.rglob("*.jsonl")
            if not p.name.startswith("tmp_"))
        print(f"[信息] 共发现 {len(jsonl_files)} 个 jsonl 文件")

        # canonical_name -> 命中记录列表（按文件处理顺序追加，天然按文件聚集）
        results: dict[str, list[dict]] = defaultdict(list)
        total_bad_lines = 0      # JSON 解析失败行数
        failed_files = 0         # 整个文件读取失败数
        filtered_short = 0       # 因过短/纯标点/语气词被过滤的命中台词数

        for idx, path in enumerate(jsonl_files, 1):
            if idx % 500 == 0:
                print(f"[进度] {idx}/{len(jsonl_files)} ...")
            events, bad = self._parse_file(path)
            if bad == -1:
                failed_files += 1
                continue
            total_bad_lines += bad
            if not events:
                continue

            # stage.id 即 "obt/main/level_main_06-15_end" 形式，作为 source_file
            # （所有行的 stage.id 一致，读第一行即可；读不到时退回相对路径）
            try:
                with open(path, encoding="utf-8") as f:
                    first = json.loads(f.readline())
                source_file = first.get("stage", {}).get("id") \
                    or str(path.relative_to(input_dir)).replace("\\", "/")
            except (OSError, json.JSONDecodeError):
                source_file = str(path.relative_to(input_dir)).replace("\\", "/")
            category = self._category_of(path.relative_to(input_dir))

            for i, event in enumerate(events):
                if event["kind"] != "dialogue":
                    continue
                canonical = self.speaker_to_canonical.get(event["speaker"])
                if canonical is None:
                    continue  # 非目标干员
                text = event["text"].strip()
                if not self._is_valid_text(text):
                    filtered_short += 1
                    continue
                # 上下文：同文件内前 3 条 + 后 1 条（dialogue/narration 都算）
                before = [self._format_context(e)
                          for e in events[max(0, i - CONTEXT_BEFORE):i]]
                after = [self._format_context(e)
                         for e in events[i + 1:i + 1 + CONTEXT_AFTER]]
                results[canonical].append({
                    "source_file": source_file,
                    "category": category,
                    "speaker_original": event["speaker"],
                    # form 记录匹配到的别名（与 canonical 不同形态时有意义，
                    # 如"维什戴尔"->W、"恩希欧迪斯"->银灰）；精确匹配下同原 speaker
                    "form": event["speaker"],
                    "text": text,
                    "context_before": before,
                    "context_after": after,
                })

        # 写盘：每干员一个 jsonl，utf-8，中文不转义
        stats = {}
        for canonical in self.canonical_names:
            records = results.get(canonical, [])
            out_path = output_dir / f"{canonical}.jsonl"
            with open(out_path, "w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            cat_counts = Counter(r["category"] for r in records)
            stats[canonical] = {"total": len(records),
                                "by_category": dict(cat_counts),
                                "path": out_path}

        self._print_summary(stats, filtered_short, total_bad_lines,
                            failed_files, len(jsonl_files))
        return stats

    @staticmethod
    def _print_summary(stats: dict, filtered_short: int, total_bad_lines: int,
                       failed_files: int, total_files: int) -> None:
        """打印每干员总条数 + 按 category 的分类计数 + 过滤统计。"""
        print("\n===== 提取结果汇总 =====")
        for canonical, s in stats.items():
            cats = ", ".join(f"{c} {n}" for c, n in
                             sorted(s["by_category"].items(),
                                    key=lambda kv: -kv[1]))
            print(f"  {canonical}: 共 {s['total']} 条 | {cats or '（无）'}")
            print(f"      -> {s['path']}")
        print("\n===== 过滤与异常统计 =====")
        print(f"  处理文件：{total_files}（读取失败 {failed_files} 个）")
        print(f"  JSON 行解析失败跳过：{total_bad_lines} 行")
        print(f"  命中但因过短/纯标点/语气词被过滤：{filtered_short} 条")


def main() -> None:
    """CLI 入口：默认值即项目约定路径，直接 `python -m ...` 可跑。"""
    parser = argparse.ArgumentParser(
        description="从 ark-text-extractor 输出中提取目标干员的剧情对话")
    parser.add_argument("--input", default=str(PROJECT_ROOT / "ark-text-extractor/output/all"),
                        help="ark-text-extractor 的 all 输出目录")
    parser.add_argument("--aliases", default=str(PROJECT_ROOT / "data/operator_aliases.json"),
                        help="干员别名表 JSON")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "data/story_dialogues"),
                        help="输出目录")
    args = parser.parse_args()

    extractor = StoryDialogueExtractor(args.aliases)
    extractor.extract_all(args.input, args.output_dir)


if __name__ == "__main__":
    main()
