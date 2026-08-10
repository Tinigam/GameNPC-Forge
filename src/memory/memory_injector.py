# -*- coding: utf-8 -*-
"""
模块 14：记忆注入（MemoryInjector）

职责：
    把 MemoryStore 检索到的记忆卡片格式化成一段文本，追加到 system prompt
    尾部，让模型"想起"与自己人设相关的剧情经历。

设计要点：
    - 注入文本明确告诉模型"可以自然提及，但不要生硬背诵原文"，
      否则小模型容易整段照抄 memory_summary；
    - 每条 memory_summary 截断到 100 字，防止记忆段过长挤占对话上下文；
    - 无命中时返回空串，调用方原样使用原 system prompt（零侵入）。
"""

import re as _re

# 注入模板：标题 + 回答指令 + 防照抄指令
# （实测 0.5B 对"可以自然提及"的软指令不敏感，会无视记忆或反问用户；
#   改为明确的"结合记忆回答 + 第一人称"硬指令，并保留防照抄约束）
_MEMORY_HEADER = (
    "【你的记忆】\n"
    "以下是你亲身经历过的真实事件。如果用户的问题与这些记忆相关，"
    "请结合记忆中的经历，用第一人称回答，就像你真正记得这些事一样；"
    "不要生硬背诵原文，也不要反问用户记不记得："
)

# 单条记忆格式
_MEMORY_ITEM_TEMPLATE = "我记得在{event_name}中发生的事：{memory_summary}（相关的人：{related_people}）"
# event_name 清洗后无有效名称时的兜底格式（不点名事件，避免暴露编号）
_MEMORY_ITEM_NONAME_TEMPLATE = "我记得一段过去的经历：{memory_summary}（相关的人：{related_people}）"

# 每条摘要的最大字数
_MAX_SUMMARY_CHARS = 100

# 剧情文件编号正则：act10d5 06 / story_kalts_1_1 / level_main_06-16 等原始标识。
# r4 盲判发现模型会把注入段里的这些编号原样背进回复（元叙述回潮），
# 因此注入前必须把 event_name 中的编号剥掉，只保留人类可读的事件名。
_CODE_RE = _re.compile(r"act\w*\s*\d+|story_\w+|level_\w+|main_\w+|\b\d+[-–]\d+\b")
_PAREN_RE = _re.compile(r"[（(][^（）()]*[）)]")


def _clean_event_name(name: str) -> str:
    """清洗 event_name：剥掉文件编号与（战斗前/后）类括注。

    返回空串表示没有可读名称（如「活动 act10d5 06」清洗后只剩「活动」），
    调用方应改用不点名的兜底格式。
    """
    n = _CODE_RE.sub("", name or "")
    n = _PAREN_RE.sub("", n)
    n = n.strip(" -—_·")
    if not n or n in ("活动", "密录", "主线", "支线", "外传"):
        return ""
    return n


def _truncate(text: str, max_chars: int = _MAX_SUMMARY_CHARS) -> str:
    """超长摘要截断并加省略号。"""
    text = (text or "").strip()
    if len(text) > max_chars:
        return text[:max_chars] + "……"
    return text


def _format_related_people(card: dict) -> str:
    """related_people 统一格式化为顿号连接的字符串。"""
    people = card.get("related_people") or []
    if not isinstance(people, (list, tuple)):
        people = [str(people)]
    return "、".join(str(p) for p in people) if people else "无"


class MemoryInjector:
    """记忆注入器：检索 -> 格式化 -> 产出可拼进 system prompt 的记忆段。"""

    def __init__(self, store):
        """store：已加载卡片/索引的 MemoryStore 实例。"""
        self.store = store

    def build_memory_context(self, user_message: str, max_memories: int = 2) -> str:
        """检索与 user_message 相关的记忆并格式化为注入文本。

        返回：
            非空字符串 —— 以【你的记忆】开头的完整注入段；
            空串 —— 无命中（阈值过滤后没有相关记忆）或库为空。
        """
        hits = self.store.retrieve(user_message, top_k=max_memories)
        if not hits:
            return ""

        items = []
        for card in hits:
            # event_name 先过编号清洗（防元叙述回潮）；清洗后无可读名称
            # 时改用不点名的兜底格式，绝不把 act/story 编号注入 prompt
            clean_name = _clean_event_name(card.get("event_name", ""))
            if clean_name:
                items.append(_MEMORY_ITEM_TEMPLATE.format(
                    event_name=clean_name,
                    memory_summary=_truncate(card.get("memory_summary", "")),
                    related_people=_format_related_people(card),
                ))
            else:
                items.append(_MEMORY_ITEM_NONAME_TEMPLATE.format(
                    memory_summary=_truncate(card.get("memory_summary", "")),
                    related_people=_format_related_people(card),
                ))
        return _MEMORY_HEADER + "\n\n" + "\n".join(items)


if __name__ == "__main__":
    # ==================== 自测：假 store + 注入格式化 ====================
    # 不加载真实 embedder，用手工构造的 store 验证格式化与截断逻辑。
    class _FakeStore:
        """模拟 MemoryStore.retrieve 的最小替身。"""
        def __init__(self, hits):
            self._hits = hits
        def retrieve(self, query, top_k=2, threshold=0.5):
            return self._hits[:top_k]

    long_summary = "这是一次非常漫长的行动，" + "细节" * 80  # 远超 100 字
    card = {
        "event_id": "fake_001",
        "event_name": "切尔诺伯格营救行动",
        "memory_summary": long_summary,
        "related_people": ["博士", "ACE"],
    }

    # 1) 有命中：应产出带头部的注入段，摘要被截到 100 字 + 省略号
    injector = MemoryInjector(_FakeStore([card]))
    ctx = injector.build_memory_context("还记得切城的事吗")
    assert ctx.startswith("【你的记忆】"), ctx
    assert "不要生硬背诵原文" in ctx
    assert "我记得在切尔诺伯格营救行动中发生的事：" in ctx
    assert "（相关的人：博士、ACE）" in ctx
    assert "……" in ctx and len(long_summary) > _MAX_SUMMARY_CHARS
    print("---- 注入段示例 ----")
    print(ctx)
    print("--------------------")

    # 2) 无命中：返回空串
    injector_empty = MemoryInjector(_FakeStore([]))
    assert injector_empty.build_memory_context("今天天气如何") == ""

    print("[自测] memory_injector.py 全部断言通过。")
