# -*- coding: utf-8 -*-
"""
模块 15：人格分析器（PersonalityAnalyzer）

方法论（PLAN N4 定调）：
    0.5B 小模型不做精细结构化输出，人格画像全部由**规则统计**生成：
    对 data/story_dialogues/{中文名}.jsonl 里该干员的每一句台词做
    称呼 / 句长 / 情感关键词 / 高频词 / 自称 / 标点 / form 七个维度的统计，
    再用**模板**把统计量拼成人格报告文本。产物带 "draft": true，
    定位是"可人工编辑的草稿"，不是最终结论。

    其中 big_five 是由统计量到 1-5 分的**粗略规则映射**（见 _estimate_big_five
    的逐条注释），只能反映台词层面的大致倾向，请勿当作心理学测量结果。

输入：
    data/story_dialogues/{中文名}.jsonl   —— 剧情对话（字段 text/form/category 等）
    data/memories/{key}_memories.json     —— 记忆卡片（情感标签/相关人物/强度）
    data/raw/operators/{中文名}_parsed.json —— 基础 persona（备用参考）
    data/operator_aliases.json            —— 异格别名表（form 归组参考）

输出：
    data/personas/{key}_persona_enhanced.json

CLI：
    python -m src.personality.personality_analyzer                 # 全部 5 人
    python -m src.personality.personality_analyzer --operator amiya
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

# 项目根目录（本文件在 src/personality/ 下，上两级即根）
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# 中文名 -> operator key（与全项目一致的映射）
OPERATORS = {
    "阿米娅": "amiya",
    "凯尔希": "kaltsit",
    "银灰": "silverash",
    "W": "w",
    "能天使": "exusiai",
}

# ---------------- 词表（规则统计的"骨架"） ----------------

# 称呼候选：统计这些称呼在台词中的出现率，推断亲疏与敬语习惯
ADDRESS_TERMS = ["博士", "医生", "各位", "大家", "你", "您"]

# 自称候选：第一个非零者视为主要自称
SELF_TERMS = ["我", "我们", "在下", "人家", "老子", "本人", "俺", "吾"]

# 情感关键词表：每个词命中一次记一分，最后按类别归一化成占比。
# 词表刻意保持小而准（宁可漏判，避免"小心"这种词在无关语境里大量误判——
# 所以"小心"只算在 fear 里且权重靠占比稀释，属可接受的粗略近似）。
EMOTION_LEXICON = {
    "joy":   ["开心", "高兴", "喜欢", "快乐", "哈哈", "笑", "棒", "太好了", "好玩", "有趣"],
    "sad":   ["悲伤", "难过", "伤心", "痛苦", "哭", "眼泪", "遗憾", "可惜", "绝望", "失去"],
    "anger": ["愤怒", "生气", "可恶", "混蛋", "恨", "滚", "该死", "岂有此理"],
    "fear":  ["害怕", "担心", "紧张", "危险", "恐惧", "不安", "小心", "警惕"],
    "care":  ["没事吧", "没事吗", "照顾", "保护", "温柔", "放心", "休息", "辛苦", "别勉强", "注意身体"],
    "firm":  ["一定", "必须", "责任", "使命", "相信", "坚持", "守护", "不会放弃", "无论如何", "承诺"],
    "doubt": ["为什么", "怎么", "难道", "究竟", "到底", "什么意思"],
}
EMOTION_CN = {
    "joy": "喜悦", "sad": "悲伤", "anger": "愤怒", "fear": "担忧",
    "care": "关怀", "firm": "坚定", "doubt": "疑惑",
}

# 高频词统计用的停用词：常见虚词/语气词 + 称呼类（称呼单独有 address_patterns 统计）
STOPWORDS = set("""
的 了 和 是 在 我 你 他 她 它 我们 你们 他们 这 那 这个 那个 这些 那些 就 都 也 不 没有 没 有
什么 吗 呢 吧 啊 呀 嘛 哦 嗯 哈 哪 谁 怎么 怎样 为什么 还是 就是 不是 不要 别 请 谢谢 对不起
很 太 最 更 已经 曾经 正在 要 会 能 可能 可以 应该 得 着 过 地 之 与 及 或 而且 不过 但是 但
因为 所以 如果 虽然 只是 只有 即使 无论 一个 一些 一下 一点 这样 那样 这么 那么 这里 那里
现在 以后 之前 今天 明天 昨天 时候 东西 事情 情况 地方 人们 自己 大家 各位 博士 医生
说 做 去 来 看 走 想 让 把 被 跟 向 从 到 给 对 于 上 下 中 里 前 后 多 少 好 坏 大 小
再 又 还 仍 才 刚 将 曾 每 各 另 其他 全部 所有 任何 每 某 此 其
""".split())

# 剧情专名：jieba 默认词库不认识这些人名/地名，会切成"凯尔"+"米娅"之类的碎片，
# 统计前注册为用户词，保证 top 词可读。
PROPER_NOUNS = [
    "阿米娅", "凯尔希", "谢拉格", "德克萨斯", "维什戴尔", "特蕾西娅", "恩希欧迪斯",
    "蕾缪乐", "能天使", "银灰", "塔露拉", "陈晖洁", "杜宾", "临光", "赫德雷",
    "伊内丝", "梅菲斯特", "浮士德", "米莎", "爱国者", "霜星", "拉特兰", "卡兹戴尔",
    "罗德岛", "整合运动", "维多利亚", "乌萨斯", "萨卡兹", "希瓦艾什", "喀兰",
]


def _resolve(p) -> Path:
    """相对路径一律相对项目根目录解析。"""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _load_jsonl(path: Path) -> list:
    """读 jsonl 为 dict 列表，带中文报错。"""
    if not path.exists():
        raise FileNotFoundError(f"[人格] 找不到剧情对话文件：{path}\n"
                                f"请先运行剧情提取流程生成该文件。")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_memory_cards(path: Path) -> list:
    """读记忆卡片，兼容顶层 list 与 dict 包裹两种结构；文件缺失返回空列表。"""
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get("memories") or data.get("cards") or []
    return []


def _split_sentences(text: str) -> list:
    """按中英语句末标点切句（省略号单独处理：连续点/… 视为句末）。"""
    parts = re.split(r"[。！？!?；;]|\.{2,}|…+", text)
    return [s.strip() for s in parts if s.strip()]


class PersonalityAnalyzer:
    """单个干员的人格分析器：规则统计 + 模板生成。"""

    def __init__(self, operator_cn: str,
                 story_dir="data/story_dialogues",
                 memories_dir="data/memories",
                 parsed_dir="data/raw/operators",
                 aliases_path="data/operator_aliases.json"):
        if operator_cn not in OPERATORS:
            raise ValueError(f"[人格] 未知干员「{operator_cn}」，可选：{list(OPERATORS.keys())}")
        self.operator_cn = operator_cn
        self.operator_key = OPERATORS[operator_cn]
        self.dialogues = _load_jsonl(_resolve(story_dir) / f"{operator_cn}.jsonl")
        self.memories = _load_memory_cards(_resolve(memories_dir) / f"{self.operator_key}_memories.json")
        parsed_path = _resolve(parsed_dir) / f"{operator_cn}_parsed.json"
        self.parsed = {}
        if parsed_path.exists():
            with open(parsed_path, "r", encoding="utf-8") as f:
                self.parsed = json.load(f)
        aliases_file = _resolve(aliases_path)
        self.aliases = []
        if aliases_file.exists():
            with open(aliases_file, "r", encoding="utf-8") as f:
                self.aliases = json.load(f).get(operator_cn, [])

    # ---------------- 各维度规则统计 ----------------

    def _stat_sentence(self, texts: list) -> dict:
        """句长分布：平均句长 + 短句(<10 字)占比。"""
        lengths = []
        for t in texts:
            lengths.extend(len(s) for s in _split_sentences(t))
        if not lengths:
            return {"avg_sentence_len": 0.0, "short_ratio": 0.0, "sentence_count": 0}
        avg = sum(lengths) / len(lengths)
        short = sum(1 for n in lengths if n < 10) / len(lengths)
        return {"avg_sentence_len": round(avg, 1),
                "short_ratio": round(short, 3),
                "sentence_count": len(lengths)}

    def _stat_addresses(self, texts: list) -> dict:
        """称呼模式：每个称呼的出现次数与每百句出现率。"""
        n = max(1, len(texts))
        patterns = {}
        for term in ADDRESS_TERMS:
            count = sum(t.count(term) for t in texts)
            if count:
                patterns[term] = {"count": count, "per_100_lines": round(count / n * 100, 1)}
        return patterns

    def _stat_self_reference(self, texts: list) -> dict:
        """自称习惯：统计各自称词出现次数（"我们"单列，便于区分个体/集体意识）。"""
        counts = {}
        for term in SELF_TERMS:
            c = sum(t.count(term) for t in texts)
            if c:
                counts[term] = c
        return counts

    def _stat_punctuation(self, texts: list) -> dict:
        """标点风格：省略号 / 感叹号 / 问号 每千字密度。"""
        total_chars = max(1, sum(len(t) for t in texts))
        ell = sum(t.count("……") + len(re.findall(r"\.{2,}", t)) + t.count("…") for t in texts)
        exc = sum(t.count("！") + t.count("!") for t in texts)
        que = sum(t.count("？") + t.count("?") for t in texts)
        per = lambda c: round(c / total_chars * 1000, 1)  # noqa: E731（单表达式 lambda 更直观）
        return {"ellipsis_density": per(ell), "exclaim_density": per(exc), "question_density": per(que)}

    def _stat_emotions(self, texts: list) -> dict:
        """情感分布：情感关键词命中数归一化为占比（全部为空则返回空 dict）。"""
        hits = Counter()
        for t in texts:
            for emo, words in EMOTION_LEXICON.items():
                for w in words:
                    hits[emo] += t.count(w)
        total = sum(hits.values())
        if not total:
            return {}
        return {EMOTION_CN[k]: round(v / total, 3) for k, v in hits.most_common()}

    def _stat_top_words(self, texts: list, top_n: int = 20) -> list:
        """高频实词 top20：jieba 分词 + 去停用词，只保留长度>=2 的中文词
        （单字词噪声大，称谓/虚词已进停用表）。"""
        import jieba  # 延迟导入：只有统计高频词时才需要分词器
        for noun in PROPER_NOUNS:
            jieba.add_word(noun)  # 注册剧情专名，避免人名/地名被切碎
        counts = Counter()
        for t in texts:
            for w in jieba.lcut(t):
                w = w.strip()
                if len(w) >= 2 and w not in STOPWORDS and re.fullmatch(r"[一-鿿]+", w):
                    counts[w] += 1
        return [[w, c] for w, c in counts.most_common(top_n)]

    def _stat_forms(self, rows: list) -> dict:
        """form 分布：每个 form 的台词数、占比，以及该 form 的句长/情感差异
        （异格成长轨迹的素材，如 银灰 vs 恩希欧迪斯、W vs 维什戴尔）。"""
        by_form = {}
        for r in rows:
            by_form.setdefault(r.get("form") or self.operator_cn, []).append(r.get("text", ""))
        total = max(1, len(rows))
        forms = {}
        for form, texts in sorted(by_form.items(), key=lambda kv: -len(kv[1])):
            forms[form] = {
                "count": len(texts),
                "ratio": round(len(texts) / total, 3),
                **self._stat_sentence(texts),
                "emotion_dist": self._stat_emotions(texts),
            }
        return forms

    # ---------------- 模板生成（统计量 -> 人格描述文本） ----------------

    def _infer_core_traits(self, stats: dict) -> list:
        """由情感分布 + 节奏/标点统计推断 3-5 个核心特质标签（规则见各行注释）。"""
        traits = []
        emo = stats["emotion_dist"]
        top2 = list(emo.keys())[:2]
        # 前两名情感直接映射为特质（占比最高即最外显的性格面）
        trait_map = {"坚定": "意志坚定", "关怀": "温柔体贴", "喜悦": "开朗乐观",
                     "悲伤": "内心敏感", "愤怒": "嫉恶如仇", "担忧": "谨慎多虑", "疑惑": "好奇好问"}
        for e in top2:
            traits.append(trait_map.get(e, e))
        # 说话节奏：短句为主 -> 干练；长句为主 -> 缜密
        if stats["short_ratio"] >= 0.6:
            traits.append("干练果决")
        elif stats["avg_sentence_len"] >= 18:
            traits.append("深思熟虑")
        # 敬语习惯：高频用"您" -> 谦恭守礼
        if stats["address_patterns"].get("您", {}).get("per_100_lines", 0) >= 10:
            traits.append("谦恭守礼")
        # 省略号密度高 -> 欲言又止的内敛感
        if stats["ellipsis_density"] >= 12:
            traits.append("内敛含蓄")
        # 去重并限 5 个
        seen, out = set(), []
        for t in traits:
            if t not in seen:
                seen.add(t)
                out.append(t)
        return out[:5] or ["性格鲜明"]

    def _gen_speaking_style(self, stats: dict) -> str:
        """根据句长/标点/敬语统计拼接 50-100 字的说话风格描述。"""
        avg = stats["avg_sentence_len"]
        rhythm = ("句子短促利落，" if avg < 10 else
                  "句子长短适中，" if avg < 18 else "偏爱长篇表述，")
        punct = []
        if stats["exclaim_density"] >= 8:
            punct.append("感叹号多、情绪外露")
        if stats["question_density"] >= 12:
            punct.append("疑问句频繁、总在追问")
        if stats["ellipsis_density"] >= 12:
            punct.append("常用省略号、欲言又止")
        punct_txt = "；".join(punct) if punct else "标点使用平稳克制"
        addr = stats["address_patterns"]
        if addr.get("您", {}).get("per_100_lines", 0) >= 10:
            honor = "惯用敬语「您」，"
        elif addr.get("博士", {}).get("per_100_lines", 0) >= 15:
            honor = "开口常带「博士」，"
        else:
            honor = ""
        # 自称：只有特殊自称（在下/人家/老子 等）使用足够频繁才值得一提，
        # 否则如实写"以我为主"；"我们"占比高说明集体意识强
        self_ref = self._stat_self_reference([r.get("text", "") for r in self.dialogues])
        wo_count = self_ref.get("我", 0)
        rare = [k for k in ("在下", "人家", "老子", "本人", "俺", "吾")
                if self_ref.get(k, 0) >= max(20, wo_count * 0.05)]
        if rare:
            self_txt = f"标志性自称「{rare[0]}」"
        else:
            self_txt = "自称以「我」为主"
            if self_ref.get("我们", 0) >= max(1, wo_count) * 0.4:
                self_txt += "，且常说「我们」（集体意识强）"
        return (f"{honor}{self_txt}。{rhythm}平均每句约 {avg:.0f} 字；"
                f"{punct_txt}。整体语气{self._tone_word(stats)}。")

    @staticmethod
    def _tone_word(stats: dict) -> str:
        """由情感第一名+短句占比概括一个语气词。"""
        top = next(iter(stats["emotion_dist"]), "")
        return {"坚定": "沉稳有力", "关怀": "温和亲切", "喜悦": "轻快活泼",
                "悲伤": "低回感伤", "愤怒": "锐利带刺", "担忧": "谨慎克制",
                "疑惑": "探究较真"}.get(top, "自然平和")

    def _gen_stress_response(self) -> str:
        """由记忆中 emotional_intensity>=4 的卡片的情感标签聚合推断压力反应。"""
        intense = [c for c in self.memories
                   if isinstance(c.get("emotional_intensity"), (int, float))
                   and c["emotional_intensity"] >= 4]
        if not intense:
            return "高压经历记录不足，压力下的反应模式尚待补充。"
        tags = Counter(t for c in intense for t in (c.get("emotional_tags") or []))
        top = [t for t, _ in tags.most_common(3)]
        joined = "、".join(top) if top else "复杂情绪"
        return (f"经历过的重大事件（共 {len(intense)} 件高强度记忆）中，"
                f"最常出现「{joined}」的情绪；压力下倾向于以「{top[0] if top else '克制'}」应对，"
                f"而非逃避。")

    def _gen_social_pattern(self, stats: dict) -> str:
        """由 related_people 高频共现人物 + 称呼模式模板拼接社交模式。"""
        # 过滤掉"？？？"这类占位人名（无有效字符的名字不参与共现统计）
        people = Counter(p for c in self.memories for p in (c.get("related_people") or [])
                         if p and re.search(r"[一-鿿A-Za-z0-9]", str(p)))
        top_people = "、".join(p for p, _ in people.most_common(3)) or "暂无记录"
        addr = stats["address_patterns"]
        if addr.get("博士", {}).get("per_100_lines", 0) >= 15:
            relation = "言语间频繁提及「博士」，与博士关系亲近；"
        elif addr.get("您", {}).get("per_100_lines", 0) >= 10:
            relation = "对人多用敬语，保持礼貌而有分寸的距离感；"
        else:
            relation = "称呼直接，不太讲究客套；"
        crowd = "常以「大家/各位」面向集体发言。" if (
            addr.get("大家") or addr.get("各位")) else ""
        return f"{relation}{crowd}记忆中最常并肩出现的人是：{top_people}。"

    def _gen_growth_arc(self, form_stats: dict) -> str:
        """由 form 分布 + 各 form 句长/情感差异模板拼接成长轨迹；单一 form 则写说明。"""
        if len(form_stats) <= 1:
            only = next(iter(form_stats), self.operator_cn)
            return (f"剧情台词几乎全部以「{only}」单一形态出现，"
                    f"暂无多形态对照数据，成长轨迹有待补充。")
        # 多 form：对比台词量最多与其次的两个形态的句长与主导情绪
        items = sorted(form_stats.items(), key=lambda kv: -kv[1]["count"])
        (f1, s1), (f2, s2) = items[0], items[1]
        len_diff = s2["avg_sentence_len"] - s1["avg_sentence_len"]
        rhythm = ("更趋简短" if len_diff < -2 else "更偏长篇" if len_diff > 2 else "节奏相近")
        e1 = next(iter(s1["emotion_dist"]), "平稳")
        e2 = next(iter(s2["emotion_dist"]), "平稳")
        emo_txt = (f"主导情绪均为「{e1}」" if e1 == e2
                   else f"主导情绪由「{e1}」转向「{e2}」")
        return (f"「{f1}」是主要形态（{s1['count']} 条，{s1['ratio'] * 100:.0f}%），"
                f"「{f2}」形态占 {s2['ratio'] * 100:.0f}%；从「{f1}」到「{f2}」，"
                f"句长{rhythm}，{emo_txt}，"
                f"可见其在不同身份/时期的心境变化。")

    def _gen_emotional_range(self, stats: dict) -> str:
        """情感分布的文字描述。"""
        emo = stats["emotion_dist"]
        if not emo:
            return "台词中未检出明显情感关键词，情绪表达较为内敛。"
        parts = [f"{k}占 {v * 100:.0f}%" for k, v in list(emo.items())[:4]]
        top = next(iter(emo))
        return f"主导情绪为「{top}」；" + "，".join(parts) + "。"

    def _estimate_big_five(self, stats: dict) -> dict:
        """big_five 的粗略规则映射（1-5 分）。

        注意：以下公式只是把台词统计量线性映射到 1-5 区间的主观估计，
        反映"台词风格看起来像哪种性格"，不具备心理学测量意义。
        """
        emo = stats["emotion_dist"]
        # 各情绪占比（0-1），缺省 0；emo 的 key 是中文，转成英文 key 便于下面引用
        share = {en: emo.get(cn, 0.0) for en, cn in EMOTION_CN.items()}
        clamp = lambda x: round(max(1.0, min(5.0, x)), 1)  # noqa: E731

        variety = sum(1 for v in emo.values() if v >= 0.08)  # 情绪多样性（占比>=8% 的类别数）
        q = stats["question_density"]
        e = stats["exclaim_density"]
        ell = stats["ellipsis_density"]
        return {
            # 开放性：情绪越多样、越爱发问 -> 越开放
            "openness": clamp(2.0 + variety * 0.3 + min(q / 20, 1.0)),
            # 尽责性：坚定占比高、敬语多 -> 越尽责
            "conscientiousness": clamp(2.0 + share["firm"] * 4
                                       + (0.5 if stats["address_patterns"].get("您") else 0)),
            # 外向性：喜悦多、感叹号密、句子短 -> 越外向
            "extraversion": clamp(1.5 + share["joy"] * 4 + min(e / 30, 1.0) * 1.5
                                  + (0.3 if stats["short_ratio"] >= 0.6 else 0)),
            # 宜人性：关怀占比高、爱称"大家"、用"您" -> 越宜人
            "agreeableness": clamp(2.0 + share["care"] * 4
                                   + (0.5 if stats["address_patterns"].get("您") else 0)
                                   + (0.3 if stats["address_patterns"].get("大家") else 0)),
            # 神经质：负面（悲伤/担忧/愤怒）占比高、省略号多 -> 越高
            "neuroticism": clamp(1.0 + (share["sad"] + share["fear"] + share["anger"]) * 4
                                 + min(ell / 25, 1.0) * 1.5),
        }

    # ---------------- 主流程 ----------------

    def analyze(self) -> dict:
        """跑全部统计并生成增强人设 dict。"""
        texts = [r.get("text", "") for r in self.dialogues]
        form_stats = self._stat_forms(self.dialogues)

        stats = {
            **self._stat_sentence(texts),
            **self._stat_punctuation(texts),
            "address_patterns": self._stat_addresses(texts),
            "self_reference": self._stat_self_reference(texts),
            "top_words": self._stat_top_words(texts),
            "emotion_dist": self._stat_emotions(texts),
            "form_distribution": {f: s["ratio"] for f, s in form_stats.items()},
        }

        core_traits = self._infer_core_traits(stats)
        speaking_style = self._gen_speaking_style(stats)
        stress_response = self._gen_stress_response()
        forms = list(form_stats.keys())

        # 每个 form 一段模板说明
        form_notes = {}
        for form, s in form_stats.items():
            top_emo = next(iter(s["emotion_dist"]), "平稳")
            form_notes[form] = (
                f"「{form}」形态台词 {s['count']} 条（占 {s['ratio'] * 100:.0f}%），"
                f"平均句长 {s['avg_sentence_len']:.0f} 字，主导情绪为「{top_emo}」。"
            )

        persona = {
            "core_traits": core_traits,
            "speaking_style": speaking_style,
            "stress_response": stress_response,
            "social_pattern": self._gen_social_pattern(stats),
            "growth_arc": self._gen_growth_arc(form_stats),
            "emotional_range": self._gen_emotional_range(stats),
            "big_five": self._estimate_big_five(stats),
        }

        return {
            "name": self.operator_cn,
            "operator_key": self.operator_key,
            "forms": forms,
            "aliases": self.aliases,
            "dialogue_count": len(self.dialogues),
            "stats": stats,
            "persona": persona,
            "form_specific_notes": form_notes,
            "system_prompt_template": (
                f"你是{self.operator_cn}。{'，'.join(core_traits)}。"
                f"说话风格：{speaking_style.rstrip('。')}。"
                f"面对压力时：{stress_response.rstrip('。')}。"
                f"请用第一人称回复，保持角色一致性。"
            ),
            "draft": True,  # 规则统计草稿，人工可编辑
        }

    def save(self, out_dir="data/personas") -> Path:
        """analyze() 并写入 {out_dir}/{key}_persona_enhanced.json。"""
        result = self.analyze()
        out_dir = _resolve(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{self.operator_key}_persona_enhanced.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"[人格] {self.operator_cn}（{self.operator_key}）："
              f"{result['dialogue_count']} 条台词 -> {out_path}")
        return out_path


def main():
    parser = argparse.ArgumentParser(description="人格分析器：规则统计生成增强人设")
    parser.add_argument("--operator", default=None, help="干员 key（如 amiya）；不指定则跑全部 5 人")
    args = parser.parse_args()

    targets = ([cn for cn, k in OPERATORS.items() if k == args.operator]
               if args.operator else list(OPERATORS.keys()))
    if not targets:
        print(f"[人格] 未知 operator：{args.operator}，可选：{list(OPERATORS.values())}")
        return 1

    for cn in targets:
        try:
            PersonalityAnalyzer(cn).save()
        except FileNotFoundError as e:
            print(e)

    # 结束摘要：每人一行关键统计
    print("\n[人格] 摘要：")
    for cn in targets:
        key = OPERATORS[cn]
        out_path = _resolve("data/personas") / f"{key}_persona_enhanced.json"
        if not out_path.exists():
            continue
        with open(out_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        s = d["stats"]
        top_emo = next(iter(s["emotion_dist"]), "-")
        top_words = "、".join(w for w, _ in s["top_words"][:5])
        print(f"  {cn}：{d['dialogue_count']} 条，平均句长 {s['avg_sentence_len']} 字，"
              f"主导情绪 {top_emo}，top 词：{top_words}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
