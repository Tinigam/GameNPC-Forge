# -*- coding: utf-8 -*-
"""P2 记忆系统验收：对比有/无记忆注入下同一路线的回复差异。"""
from src.inference import NPCManager

mgr = NPCManager()

q1 = "你还记得霜星吗？"
print("=" * 60)
print(f"[验收 P2a] @阿米娅 {q1}（记忆开启）")
print("  阿米娅:", mgr.chat("阿米娅", [], q1, use_memory=True))
print("-" * 60)
print(f"[验收 P2b] @阿米娅 {q1}（--no-memory 对照）")
print("  阿米娅:", mgr.chat("阿米娅", [], q1, use_memory=False))

q2 = "你和维什戴尔是什么关系？"
print("=" * 60)
print(f"[验收 P2c] @W {q2}（记忆开启）")
print("  W:", mgr.chat("W", [], q2, use_memory=True))
print("-" * 60)
print(f"[验收 P2d] @W {q2}（--no-memory 对照）")
print("  W:", mgr.chat("W", [], q2, use_memory=False))

print("=" * 60)
print("[验收 P2e] memory 阿米娅 —— 记忆卡片列表")
for m in mgr.list_memories("阿米娅"):
    print(f"  - {m['event_name']}：{m['memory_summary'][:40]}...")
print("MEMORY_ACCEPTANCE_DONE")
