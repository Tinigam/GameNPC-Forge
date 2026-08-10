# -*- coding: utf-8 -*-
"""
模块 9：干员数据解析清洗
================================

读取爬虫落盘的 data/raw/operators/{干员名}.json，做三件事：

1. extract_persona   —— 把 profile + personality + profession + faction
   综合成一段 100-200 字的 persona（角色设定描述），供 system prompt 使用。
2. categorize_voice_lines —— 清洗并分流台词：
   >=10 字的进主 voice_lines（List[str]）；<10 字的短台词不再丢弃（R3 调整），
   分流进 catchphrases（List[dict]，保留 title/type）——它们信息量低，
   但正是角色的口头禅 / 性格标记，供模块 10 配情境构造训练样本。
   同时剥离解锁标注残留，去除纯功能性重复。
3. generate_topics   —— 从台词与档案中提取 5-8 个常聊话题关键词。

输出 data/raw/operators/{干员名}_parsed.json，供模块 10 构造训练集使用。

运行方式：
    python -m src.crawler.operator_parser
    （解析 raw 目录下全部干员，打印每位干员保留的台词数）
"""

import json
import re
from pathlib import Path

# 项目根目录 = 本文件向上三级（src/crawler/operator_parser.py -> 项目根）
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "operators"

# 纯功能性台词黑名单：去掉标点空白后命中这些内容的 >=10 字台词直接丢弃。
# 注意：黑名单里的条目几乎都是 <10 字的短句，R3 调整后它们不会走到这里
# （已在长度判断处分流进 catchphrases），此表只兜底过滤极少数漏网长句。
FUNCTIONAL_BLACKLIST = {
    "是", "好", "好的", "嗯", "哦", "欸", "啊",
    "了解", "收到", "明白", "知道了", "我知道了", "嗯我知道了",
    "行动开始", "明日方舟", "开始行动", "出发",
}

# 话题词典：话题名 -> 触发关键词列表。
# 扫描台词与档案文本，统计每个话题的出现次数，取排名靠前的作为常聊话题。
TOPIC_KEYWORDS = {
    "博士": ["博士"],
    "工作": ["工作", "任务", "事务", "文件", "加班"],
    "罗德岛": ["罗德岛", "罗得岛"],
    "源石病": ["源石", "矿石病", "感染者", "天灾"],
    "过去": ["过去", "记忆", "曾经", "故乡", "家乡", "以前"],
    "音乐": ["音乐", "小提琴", "歌", "演奏", "旋律"],
    "大家": ["大家", "同伴", "伙伴", "队友", "孩子们"],
    "战斗": ["战斗", "作战", "战场", "敌人", "胜利"],
    "未来": ["未来", "理想", "希望", "梦想", "明天"],
    "休息": ["休息", "累", "疲惫", "睡"],
    "信任": ["信赖", "信任", "相信", "约定"],
    "食物": ["吃", "喝", "料理", "食物", "苹果派", "餐"],
    "金钱": ["钱", "报酬", "工资", "交易", "生意"],
    "家人": ["家人", "父亲", "母亲", "兄", "妹"],
}

# 心情（mood）关键词规则：扫描 persona 与台词文本，命中即追加对应描述。
MOOD_RULES = [
    (["关心", "温柔", "照顾", "守护", "体贴"], "关心他人，温和"),
    (["脆弱", "迷茫", "不安", "悲伤", "绝望", "痛苦"], "偶尔脆弱"),
    (["冷静", "理性", "严肃", "克制", "严谨"], "冷静克制"),
    (["活泼", "开朗", "笑容", "乐观", "嘿嘿"], "活泼开朗"),
    (["沉稳", "成熟", "老练"], "沉稳可靠"),
    (["孤独", "寂寞", "怀念"], "带着一丝孤独感"),
    (["执着", "信念", "坚信", "希望"], "坚定而有信念"),
    (["戏谑", "嘲讽", "疯狂", "愉悦"], "张扬戏谑"),
    (["慵懒", "麻烦", "随便"], "随性慵懒"),
]


class OperatorParser:
    """干员原始数据解析器。

    用法示例：
        parser = OperatorParser()
        with open("data/raw/operators/阿米娅.json", encoding="utf-8") as f:
            raw = json.load(f)
        parsed = parser.parse(raw)
        parser.save_parsed("阿米娅", parsed)
    """

    # ------------------------------------------------------------------
    # persona 生成
    # ------------------------------------------------------------------

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """按中文句读把文本切成句子（保留句末标点）。"""
        return [s for s in re.split(r"(?<=。)", text) if s.strip()]

    def extract_persona(self, operator_data: dict) -> str:
        """综合档案字段生成 100-200 字的 persona（角色设定描述）。

        素材来源：profile（档案介绍）、personality（爬虫生成的性格概括）、
        profession / faction / name / codename。规则模板拼接即可，
        过长时在句边界截断，过短时用通用句式补足。
        """
        name = operator_data.get("name", "")
        profession = operator_data.get("profession", "")
        faction = operator_data.get("faction", "")
        profile = operator_data.get("profile", "")
        personality = operator_data.get("personality", "")

        parts = []
        # ① 身份句：姓名 + 阵营 + 职业
        if faction and profession:
            parts.append(f"{name}是{faction}的{profession}干员。")
        elif profession:
            parts.append(f"{name}是一名{profession}干员。")
        else:
            parts.append(f"{name}是罗德岛的一名干员。")
        # ② 档案介绍：基础档案中"【代号】阿米娅【性别】女……"这类键值对行
        # 只是设定表，不是叙述性文字，拼进 persona 会很生硬，这里按行过滤掉
        # 以【开头的行，只保留客观履历等自然语句，取前两句（信息密度最高）。
        if profile:
            narrative_lines = [ln for ln in profile.split("\n")
                               if ln.strip() and not ln.strip().startswith("【")]
            parts.extend(self._split_sentences("".join(narrative_lines))[:2])
        # ③ 性格概括
        if personality:
            parts.append(personality)

        persona = "".join(parts)
        # 过长：在句边界截断到 200 字以内
        if len(persona) > 200:
            kept = ""
            for s in self._split_sentences(persona):
                if len(kept) + len(s) > 200:
                    break
                kept += s
            persona = kept or persona[:200]
        # 过短：补通用句式，保证信息量不低于 100 字（素材缺失时兜底）
        if len(persona) < 100:
            persona += (
                f"说话时会展现出符合{profession or '干员'}身份的一面，"
                "对博士的态度真诚，言语间能感受到其独特的处事方式与个人魅力。"
            )
            if len(persona) > 200:
                persona = persona[:200]
        return persona

    def extract_mood(self, operator_data: dict, persona: str) -> str:
        """基于关键词规则生成 mood（说话风格短语，如"关心他人，温和，偶尔脆弱"）。"""
        # 扫描 persona + 全部台词原文，命中规则即收集
        corpus = persona + "".join(
            v.get("text", "") for v in operator_data.get("voice_lines", [])
            if isinstance(v, dict))
        moods = []
        for keywords, mood in MOOD_RULES:
            if any(k in corpus for k in keywords) and mood not in moods:
                moods.append(mood)
        return "，".join(moods[:3]) if moods else "自然真诚"

    # ------------------------------------------------------------------
    # 台词清洗
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(text: str) -> str:
        """去掉标点与空白，用于和功能性黑名单比对。"""
        return re.sub(r"[。？！…，、,.!?~～…\s]", "", text)

    @classmethod
    def _clean_residue(cls, text: str) -> str:
        """剥离台词中可能残留的解锁标注与占位符（爬虫已处理过，这里双保险）。"""
        text = re.sub(r"\{\{DrName[^}]*\}\}", "博士", text)
        text = re.sub(r"[（(]\s*提升[^）)]*[）)]", "", text)
        text = re.sub(r"[（(]\s*初始[^）)]*[）)]", "", text)
        return text.strip()

    def categorize_voice_lines(self, voice_lines: list[dict]
                               ) -> tuple[list[str], list[dict]]:
        """清洗台词列表，返回 (主台词 List[str], 口头禅 List[dict])。

        R3 调整（按用户反馈）：<10 字的短台词**不再丢弃**，而是分流处理——
        它们信息量低，但正是角色的口头禅 / 性格标记（如"是。""了解。""
        欸嘿嘿……"），后续会配上匹配的情境单独进入训练集：
        - >= 10 字：进主 voice_lines（List[str]，供 persona / SFT 主样本使用）；
        - < 10 字：进 catchphrases（List[dict]，保留原始 title/type，
          供模块 10 按情境匹配构造口头禅样本）。

        主台词过滤规则：
        - 剥离解锁标注残留后再判长度；
        - 规范化后命中纯功能性黑名单的 >=10 字台词仍丢弃（极少数）；
        - 去重并保持原始顺序。
        """
        kept, seen = [], set()
        catchphrases, seen_cp = [], set()
        for item in voice_lines:
            # 兼容两种输入：dict（raw 抓取格式）或纯字符串
            if isinstance(item, dict):
                title, text = item.get("title", ""), item.get("text", "")
                type_name = item.get("type", "other")
            else:
                title, text, type_name = "", str(item), "other"
            text = self._clean_residue(text)
            if not text:
                continue
            # 短台词 -> 口头禅分流（保留 title/type 供情境匹配）
            if len(text) < 10:
                if text not in seen_cp:
                    seen_cp.add(text)
                    catchphrases.append(
                        {"title": title, "text": text, "type": type_name})
                continue
            if self._normalize(text) in FUNCTIONAL_BLACKLIST:
                continue
            if text in seen:
                continue
            seen.add(text)
            kept.append(text)
        return kept, catchphrases

    # ------------------------------------------------------------------
    # 话题提取
    # ------------------------------------------------------------------

    def generate_topics(self, operator_data: dict) -> list[str]:
        """从台词 + 档案统计话题词频，返回 5-8 个常聊话题。

        "博士"是互动核心，若出现过则固定在第一位；其余按词频排序。
        """
        corpus = operator_data.get("profile", "") + "".join(
            v.get("text", "") for v in operator_data.get("voice_lines", [])
            if isinstance(v, dict))
        counts = {}
        for topic, keywords in TOPIC_KEYWORDS.items():
            count = sum(corpus.count(k) for k in keywords)
            if count > 0:
                counts[topic] = count

        # 按词频降序；"博士"出现过则强制置顶
        ranked = sorted(counts, key=lambda t: -counts[t])
        if "博士" in ranked:
            ranked.remove("博士")
            ranked.insert(0, "博士")
        topics = ranked[:8]
        # 不足 5 个时用通用话题补足（极端情况兜底）
        for fallback in ["日常", "心情", "闲聊"]:
            if len(topics) >= 5:
                break
            topics.append(fallback)
        return topics

    # ------------------------------------------------------------------
    # 汇总解析与落盘
    # ------------------------------------------------------------------

    def parse(self, operator_data: dict) -> dict:
        """对一份 raw 数据执行完整解析，返回 parsed dict。"""
        persona = self.extract_persona(operator_data)
        kept_lines, catchphrases = self.categorize_voice_lines(
            operator_data.get("voice_lines", []))
        return {
            "name": operator_data.get("name", ""),
            "codename": operator_data.get("codename", ""),
            "persona": persona,
            "mood": self.extract_mood(operator_data, persona),
            "profession": operator_data.get("profession", ""),
            "faction": operator_data.get("faction", ""),
            "voice_lines": kept_lines,
            # 口头禅（<10 字短台词）单独存放，保留 title/type 供情境匹配；
            # 主 voice_lines 格式不变，下游（inference.py 等）不受影响
            "catchphrases": catchphrases,
            "topics": self.generate_topics(operator_data),
            "voice_line_count": len(kept_lines),
            "catchphrase_count": len(catchphrases),
        }

    def save_parsed(self, operator_name: str, parsed_data: dict) -> Path:
        """保存解析结果到 data/raw/operators/{operator_name}_parsed.json。"""
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RAW_DIR / f"{operator_name}_parsed.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(parsed_data, f, ensure_ascii=False, indent=2)
        return out_path


if __name__ == "__main__":
    parser = OperatorParser()

    # 找出全部 raw 文件；跳过已是解析产物的 *_parsed.json
    raw_files = sorted(
        p for p in RAW_DIR.glob("*.json")
        if not p.stem.endswith("_parsed"))
    if not raw_files:
        print(f"[错误] {RAW_DIR} 下没有找到任何 raw json，"
              "请先运行 python -m src.crawler.prts_crawler")
        raise SystemExit(1)

    print("===== 解析结果汇总 =====")
    for path in raw_files:
        name = path.stem
        try:
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"  {name}: 读取失败（{exc}），已跳过")
            continue
        parsed = parser.parse(raw)
        out = parser.save_parsed(name, parsed)
        print(f"  {name}: 原始 {len(raw.get('voice_lines', []))} 条 -> "
              f"主台词 {parsed['voice_line_count']} 条 + "
              f"口头禅 {parsed['catchphrase_count']} 条 | "
              f"话题 {parsed['topics']} -> {out}")
