# -*- coding: utf-8 -*-
"""终验脚本：模拟终端 Demo 的核心交互路径（非交互式），验证验收标准第 6 条。"""
from src.inference import NPCManager

mgr = NPCManager()

print("=" * 60)
print("[验收 6a] random —— 随机干员主动消息")
op, msg = None, None
import random
random.seed(7)
cn = random.choice(list(mgr.OPERATORS))
print(f"  [{cn} 主动发来消息] {mgr.proactive_message(cn)}")

print("=" * 60)
print("[验收 6b] @阿米娅 你好")
h = []
r = mgr.chat("阿米娅", h, "你好")
print(f"  阿米娅: {r}")

print("=" * 60)
print("[验收 6c] @凯尔希 我病了")
h2 = []
r = mgr.chat("凯尔希", h2, "我病了")
print(f"  凯尔希: {r}")

print("=" * 60)
print("[验收 6d] @W 今天任务怎么样")
h3 = []
r = mgr.chat("W", h3, "今天任务怎么样")
print(f"  W: {r}")

print("=" * 60)
print("[验收 6e] 多轮对话上下文（阿米娅，第二轮引用第一轮）")
r1 = mgr.chat("阿米娅", h, "我今天工作好累")
h.append({"role": "user", "content": "我今天工作好累"})
h.append({"role": "assistant", "content": r1})
print(f"  阿米娅(轮1): {r1}")
r2 = mgr.chat("阿米娅", h, "那我刚才说我怎么了？")
print(f"  阿米娅(轮2): {r2}")
print("DEMO_ACCEPTANCE_DONE")
