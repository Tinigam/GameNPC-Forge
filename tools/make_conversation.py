# -*- coding: utf-8 -*-
"""
10 轮对话实录：与阿米娅的完整多轮对话（记忆开启），产出：
    docs/experiments/conversation.json   实录文本
    docs/experiments/conversation.png    终端风格"截图"（PIL 渲染，非伪造屏幕截图）

对话设计覆盖：问候 / 日常 / 记忆唤起 / 记忆追问 / 虚假前提（边界）/ 口头禅 /
            多轮引用 / 身份认知 / 轻松闲聊 / 告别

用法：.venv/Scripts/python tools/make_conversation.py
"""
import json
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # 直接以脚本方式运行时也能 import src

from src.inference import NPCManager
EXP = ROOT / "docs" / "experiments"

# 10 轮用户输入（括号内为该轮考察点注释，不进实录）
USER_TURNS = [
    "阿米娅，你好呀，今天工作忙吗？",
    "我刚打完一场硬仗回来，感觉有点累。",
    "谢谢。对了，你还记得霜星吗？",
    "当时她的情感倒灌进你的意识，是什么感觉？",
    "……说起来，你在企鹅物流送快递的时候喜欢跑哪条线路？",
    "哈哈，没关系。博士戳了戳你。",
    "我刚才说我为什么觉得累，你还记得吗？",
    "你觉得自己是个什么样的领袖？",
    "别想太多啦，今晚想吃点什么？我请客。",
    "晚安，阿米娅。明天见。",
]

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"  # 微软雅黑（Windows 自带）


def run_conversation() -> list:
    """跑 10 轮对话，返回 [{turn, user, reply, memory_hits}]。"""
    mgr = NPCManager()
    history = []
    transcript = []
    for i, user_msg in enumerate(USER_TURNS, 1):
        reply = mgr.chat("阿米娅", history, user_msg, use_memory=True)
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": reply})
        transcript.append({"turn": i, "user": user_msg, "reply": reply})
        print(f"[{i}/10] 完成")
    return transcript


def render_png(transcript: list, out_path: Path):
    """把实录渲染成深色终端风格的 PNG（方便 README 直接引用）。"""
    font = ImageFont.truetype(FONT_PATH, 22)
    font_small = ImageFont.truetype(FONT_PATH, 16)

    # 先把内容排成行：(文本, 颜色, 字体)
    C_USER, C_NPC, C_META, C_DIM = "#7ee787", "#79c0ff", "#d2a8ff", "#8b949e"
    lines = [("GameNPC-Forge 终端实录 —— @阿米娅 × 10 轮（记忆开启）", C_DIM, font_small),
             ("=" * 72, C_DIM, font_small)]
    for t in transcript:
        lines.append((f"[第 {t['turn']} 轮]", C_DIM, font_small))
        for seg in textwrap.wrap(f"博士：{t['user']}", width=46):
            lines.append((seg, C_USER, font))
        for seg in textwrap.wrap(f"阿米娅：{t['reply']}", width=46):
            lines.append((seg, C_NPC, font))
        lines.append(("", C_DIM, font))

    line_h, pad = 34, 24
    width = 1100
    height = line_h * len(lines) + pad * 2
    img = Image.new("RGB", (width, height), "#0d1117")  # GitHub dark 风格底色
    draw = ImageDraw.Draw(img)
    y = pad
    for text, color, f in lines:
        draw.text((pad, y), text, font=f, fill=color)
        y += line_h
    img.save(out_path)
    print(f"[实录] 截图已保存：{out_path}（{len(transcript)} 轮）")


if __name__ == "__main__":
    transcript = run_conversation()
    with open(EXP / "conversation.json", "w", encoding="utf-8") as f:
        json.dump(transcript, f, ensure_ascii=False, indent=2)
    render_png(transcript, EXP / "conversation.png")
