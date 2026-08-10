# -*- coding: utf-8 -*-
"""
模块 12：记忆卡片构造器（规则骨架，不依赖 LLM）
====================================================

按 PLAN.md 第七章 M1 的定调：**规则骨架为主**，把模块 11 提取的剧情对话
（data/story_dialogues/{干员}.jsonl）按事件（source_file）聚合成"记忆卡片"。

重要说明：产物是**人工可润色的草稿**，不是最终文案——
- memory_summary 是规则模板拼出的第一人称骨架，直白但诚实；
- 每张卡片带 "draft": true 标记，impact_on_character 留空，等待人工填写；
- 情感标签 / 强度 / 关键台词均为规则统计结果，供润色时参考。

处理逻辑：
1. 按 source_file 分组，只保留 category ∈ {主线, 活动, 密录} 的组
   （guide / tutorial / sandboxperm 等噪音类别丢弃）；
2. 组打分 = 台词数*2 + 台词情感命中*3 + 上下文情感命中*1（情感词表见
   EMOTION_KEYWORDS；上下文计入是因为事件的情感氛围不只由干员自己的台词
   决定——霜星之死的重量主要在霜星的台词里，即阿米娅记录的上下文中），
   选 top N 组生成卡片（阿米娅/凯尔希/W N=12，银灰/能天使 N=8）；
3. 卡片字段见 build_card()，schema 固定，人工将以此为基础润色。

输出：data/memories/{operator_key}_memories.json
    （key = codename 小写去符号：amiya / kaltsit / silverash / w / exusiai，
      canonical→codename 从 data/raw/operators/{中文名}.json 读取）

运行方式：
    python -m src.memory.memory_builder
    （argparse 默认值即项目约定路径，直接可跑）
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# 项目根目录 = 本文件向上三级（src/memory/memory_builder.py -> 项目根）
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 参与卡片聚合的剧情类别；guide / tutorial / sandboxperm / rogue 等噪音丢弃
VALID_CATEGORIES = {"主线", "活动", "密录"}

# 每干员生成的卡片数（高光事件多的主角团给更多名额）
TOP_N = {"amiya": 12, "kaltsit": 12, "w": 12, "silverash": 8, "exusiai": 8}

# 情感关键词词表：情绪类别 -> 关键词列表。
# 覆盖通用情绪词 + 部分角色特色词（如 能天使-苹果派/派对、阿米娅-情感/小提琴）。
# 打分与 emotional_tags / emotional_intensity / key_quotes 都基于这份词表。
EMOTION_KEYWORDS = {
    "悲伤": ["对不起", "抱歉", "牺牲", "死", "眼泪", "离开", "哭", "逝去",
             "再见", "告别", "来不及", "悲伤", "难过",
             "痛苦", "疼痛", "痛"],  # "痛"是"痛苦/疼痛"的子串，重复计数是
                                     # 刻意宽松的启发式，不影响相对排序
    "坚定": ["我会", "一定", "相信", "绝不", "必须", "守护", "希望",
             "前进", "走下去", "不会放弃", "使命"],
    "愤怒": ["可恶", "住手", "混蛋", "不可原谅", "愤怒", "为什么"],
    "温柔": ["没事的", "别担心", "辛苦了", "没关系", "放心", "温柔", "累了"],
    "欢乐": ["哈哈", "苹果派", "派对", "开心", "嘿嘿", "有趣", "玩笑", "嘻嘻"],
    "恳求": ["拜托", "求求", "救救", "不要走", "等一下", "请你"],
    "怀念": ["记得", "曾经", "过去", "那时候", "回忆", "家乡", "故乡", "小提琴"],
    # 共情类：阿米娅"情绪吸收"设定的标志性用词，霜星相关章节（6-14 情感倒灌）
    # 的台词大量出现"情感/感受"，没有这一类时该高光章节会因词表盲区落选
    "共情": ["情感", "感受", "心声", "理解"],
}

# 打分权重：score = 台词数 * W_LINES + 台词情感命中 * W_OWN + 上下文情感命中 * W_CTX
# 上下文（同事件其他角色的对话/旁白）也计入情感分——事件的情感氛围不只由
# 干员自己的台词决定（霜星之死的重量主要在她的台词里，即阿米娅的上下文中）。
# W_OWN > W_CTX：自己的台词权重更高，上下文只起氛围修正作用。
W_LINES, W_OWN, W_CTX = 2, 3, 1

# key_quotes 单条最大长度（超出截断为 47 字 + "..."）
MAX_QUOTE_LEN = 50
# memory_summary 最大长度
MAX_SUMMARY_LEN = 100


class MemoryBuilder:
    """把某个干员的剧情对话聚合成记忆卡片。

    用法示例：
        builder = MemoryBuilder("data/operator_aliases.json")
        builder.build_all("data/story_dialogues", "data/raw/operators",
                          "data/memories")
    """

    def __init__(self, aliases_path: str | Path):
        """加载别名表（用于 related_people 排除干员自己的各种形态）。"""
        aliases_path = Path(aliases_path)
        if not aliases_path.exists():
            raise FileNotFoundError(f"别名表不存在：{aliases_path}")
        with open(aliases_path, encoding="utf-8") as f:
            aliases = json.load(f)
        # canonical_name -> 该干员全部 speaker 形态集合（自身，非同伴）
        self.self_names: dict[str, set[str]] = {}
        for canonical, names in aliases.items():
            if isinstance(names, list):
                self.self_names[canonical] = set(names)

    # ------------------------------------------------------------------
    # 事件 id / 名称
    # ------------------------------------------------------------------

    @staticmethod
    def _event_id(source_file: str) -> str:
        """source_file 的最后一段，去掉 level_ 前缀。

        "obt/main/level_main_06-15_end" -> "main_06-15_end"
        "obt/memory/story_cello_1_1"    -> "story_cello_1_1"
        """
        base = source_file.rsplit("/", 1)[-1]
        return base.removeprefix("level_")

    @classmethod
    def _event_name(cls, event_id: str, category: str) -> str:
        """把事件 id 格式化为可读名称。

        主线：main_06-15_end -> "主线 6-15（战斗后）"（beg/end -> 战斗前/后）
        活动：act13side_05_beg -> "活动 act13side 05（战斗前）"
              act10d5_st06     -> "活动 act10d5 06"（st 前缀去掉）
        密录：story_cello_1_1  -> "密录 story_cello_1_1"
        """
        suffix = ""
        core = event_id
        if core.endswith("_beg"):
            suffix, core = "（战斗前）", core[:-4]
        elif core.endswith("_end"):
            suffix, core = "（战斗后）", core[:-4]

        if category == "主线":
            # main_06-15 -> 主线 6-15（章节号去前导零）
            m = re.match(r"main_(\d+)-(\d+)", core)
            if m:
                return f"主线 {int(m.group(1))}-{int(m.group(2))}{suffix}"
            return f"主线 {core}{suffix}"
        if category == "活动":
            # act13side_05 -> 活动 act13side 05；st06 -> 06
            parts = core.split("_", 1)
            if len(parts) == 2:
                stage = re.sub(r"^st", "", parts[1])
                return f"活动 {parts[0]} {stage}{suffix}"
            return f"活动 {core}{suffix}"
        if category == "密录":
            return f"密录 {core}{suffix}"
        return f"{category} {core}{suffix}"

    # ------------------------------------------------------------------
    # 情感统计
    # ------------------------------------------------------------------

    @staticmethod
    def _count_emotions(texts: list[str]) -> Counter:
        """统计一组文本中各情绪类别的关键词命中次数。"""
        counts: Counter = Counter()
        for text in texts:
            for emotion, keywords in EMOTION_KEYWORDS.items():
                hits = sum(text.count(k) for k in keywords)
                if hits:
                    counts[emotion] += hits
        return counts

    @classmethod
    def _group_score(cls, records: list[dict]) -> int:
        """事件组打分 = 台词数*W_LINES + 台词情感命中*W_OWN + 上下文命中*W_CTX。"""
        own = sum(cls._count_emotions([r["text"] for r in records]).values())
        ctx = 0
        for r in records:
            ctx += sum(cls._count_emotions(
                r.get("context_before", []) + r.get("context_after", [])).values())
        return len(records) * W_LINES + own * W_OWN + ctx * W_CTX

    @staticmethod
    def _emotional_intensity(total_hits: int) -> int:
        """情感命中数归一化到 1-5：0-4 命中 -> 1，每多 5 次命中升 1 级，封顶 5。"""
        return min(5, 1 + total_hits // 5)

    # ------------------------------------------------------------------
    # 卡片字段生成
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_related_people(records: list[dict],
                                self_names: set[str]) -> list[str]:
        """从同文件记录的上下文中提取其他 speaker，按出现次数取 top5。

        上下文格式为 "speaker: text" / "旁白: text"，解析冒号前缀；
        排除"旁白"与该干员自己的全部形态（如 W 的"维什戴尔"）。
        """
        counts: Counter = Counter()
        for r in records:
            for ctx in r.get("context_before", []) + r.get("context_after", []):
                speaker = ctx.split(": ", 1)[0]
                if speaker and speaker != "旁白" and speaker not in self_names:
                    counts[speaker] += 1
        return [name for name, _ in counts.most_common(5)]

    @classmethod
    def _pick_key_quotes(cls, texts: list[str]) -> list[str]:
        """挑选本组代表性台词 top3：优先含情感词，其次按长度，每条 ≤50 字。"""
        def quote_score(text: str) -> tuple:
            hits = sum(text.count(k)
                       for kws in EMOTION_KEYWORDS.values() for k in kws)
            return (hits > 0, hits, len(text))  # 含情感词 > 命中数 > 长度

        picked = sorted(texts, key=quote_score, reverse=True)[:3]
        return [t if len(t) <= MAX_QUOTE_LEN else t[:MAX_QUOTE_LEN - 3] + "..."
                for t in picked]

    @classmethod
    def _build_summary(cls, event_name: str, related_people: list[str],
                       key_quotes: list[str]) -> str:
        """规则模板拼第一人称草稿（≤100 字，诚实但直白，待人工润色）。"""
        if related_people:
            people = "、".join(related_people[:3])
            skeleton = f"在{event_name}中，我与{people}一同经历了这一切"
        else:
            skeleton = f"在{event_name}中，我独自面对了这一切"
        summary = skeleton + "。"
        if key_quotes:
            summary += f"我曾说：「{key_quotes[0]}」"
        if len(summary) > MAX_SUMMARY_LEN:
            # 超长时优先保住骨架，截断引语
            summary = summary[:MAX_SUMMARY_LEN - 2] + "…"
        return summary

    def build_card(self, records: list[dict], category: str,
                   self_names: set[str]) -> dict:
        """把一个事件分组的全部记录聚合成一张记忆卡片（schema 固定）。"""
        texts = [r["text"] for r in records]
        event_id = self._event_id(records[0]["source_file"])
        event_name = self._event_name(event_id, category)
        emotion_counts = self._count_emotions(texts)
        # 命中 >=2 次的情绪类别，按命中数降序取最多 3 个
        tags = [e for e, n in emotion_counts.most_common() if n >= 2][:3]
        related = self._extract_related_people(records, self_names)
        quotes = self._pick_key_quotes(texts)
        return {
            "event_id": event_id,
            "event_name": event_name,
            "memory_summary": self._build_summary(event_name, related, quotes),
            "emotional_tags": tags,
            "related_people": related,
            "key_quotes": quotes,
            "impact_on_character": "",   # 留空待人工填写
            "emotional_intensity": self._emotional_intensity(
                sum(emotion_counts.values())),
            "source_count": len(records),
            # 诚实标注：规则生成的草稿，等待人工润色（见模块 docstring）
            "draft": True,
        }

    # ------------------------------------------------------------------
    # 主流程
    # ------------------------------------------------------------------

    @staticmethod
    def _operator_key(codename: str) -> str:
        """codename 小写并去非字母数字：Kal'tsit -> kaltsit。"""
        return re.sub(r"[^a-z0-9]", "", codename.lower())

    def build_for_operator(self, dialogues_path: Path, operator_key: str,
                           output_dir: Path) -> dict:
        """处理一个干员：分组 -> 打分 -> top N -> 生成卡片并写盘。"""
        with open(dialogues_path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]

        # ① 按 source_file 分组，丢弃噪音类别
        groups: dict[str, list[dict]] = defaultdict(list)
        categories: dict[str, str] = {}
        for r in rows:
            if r["category"] not in VALID_CATEGORIES:
                continue
            groups[r["source_file"]].append(r)
            categories[r["source_file"]] = r["category"]

        canonical = dialogues_path.stem
        self_names = self.self_names.get(canonical, {canonical})

        # ② 组打分（权重见 W_LINES/W_OWN/W_CTX 注释，情感分含上下文氛围）
        scored = []
        for source_file, records in groups.items():
            scored.append((self._group_score(records), source_file, records))
        # 分数降序；同分按 source_file 字典序，保证结果可复现
        scored.sort(key=lambda t: (-t[0], t[1]))

        # ③ 选 top N 生成卡片
        n = TOP_N.get(operator_key, 8)
        top = scored[:n]
        cards = [self.build_card(records, categories[source_file], self_names)
                 for _, source_file, records in top]
        # 卡片按 event_id 排序输出，阅读时按章节顺序更自然
        cards.sort(key=lambda c: c["event_id"])

        payload = {
            "name": canonical,
            "operator_key": operator_key,
            "draft": True,   # 整个文件都是规则草稿，等待人工润色
            "card_count": len(cards),
            "cards": cards,
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{operator_key}_memories.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return {"path": out_path, "cards": cards,
                "total_groups": len(groups)}

    def build_all(self, input_dir: str | Path, raw_dir: str | Path,
                  output_dir: str | Path) -> dict:
        """处理全部干员，返回 {canonical: 统计信息}。"""
        input_dir = Path(input_dir)
        raw_dir = Path(raw_dir)
        output_dir = Path(output_dir)
        if not input_dir.exists():
            raise FileNotFoundError(f"剧情对话目录不存在：{input_dir}")

        stats = {}
        for path in sorted(input_dir.glob("*.jsonl")):
            canonical = path.stem
            # canonical -> codename -> operator_key（读 raw json，不硬编码）
            raw_path = raw_dir / f"{canonical}.json"
            if raw_path.exists():
                with open(raw_path, encoding="utf-8") as f:
                    codename = json.load(f).get("codename", canonical)
            else:
                print(f"[警告] 未找到 {raw_path}，operator_key 退回干员名拼音化")
                codename = canonical
            key = self._operator_key(codename)
            try:
                stats[canonical] = self.build_for_operator(path, key, output_dir)
            except (OSError, json.JSONDecodeError) as exc:
                print(f"[错误] {canonical} 处理失败：{exc}")
        return stats


def main() -> None:
    """CLI 入口：默认值即项目约定路径，直接 `python -m ...` 可跑。"""
    parser = argparse.ArgumentParser(
        description="把剧情对话按事件聚合成记忆卡片（规则骨架草稿）")
    parser.add_argument("--input-dir",
                        default=str(PROJECT_ROOT / "data/story_dialogues"),
                        help="模块 11 的剧情对话目录")
    parser.add_argument("--aliases",
                        default=str(PROJECT_ROOT / "data/operator_aliases.json"),
                        help="干员别名表 JSON")
    parser.add_argument("--raw-dir",
                        default=str(PROJECT_ROOT / "data/raw/operators"),
                        help="raw 干员 json 目录（取 codename 映射 operator_key）")
    parser.add_argument("--output-dir",
                        default=str(PROJECT_ROOT / "data/memories"),
                        help="记忆卡片输出目录")
    args = parser.parse_args()

    builder = MemoryBuilder(args.aliases)
    stats = builder.build_all(args.input_dir, args.raw_dir, args.output_dir)

    print("\n===== 记忆卡片汇总 =====")
    for canonical, s in stats.items():
        print(f"  {canonical}: {len(s['cards'])} 张卡片"
              f"（候选事件组 {s['total_groups']} 个）-> {s['path']}")
        for c in s["cards"]:
            print(f"      {c['event_name']}（{c['source_count']} 条台词）")


if __name__ == "__main__":
    main()
