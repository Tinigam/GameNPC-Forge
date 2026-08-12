# -*- coding: utf-8 -*-
"""
同题对照实录：5 道题在早期/中期/r18 三个轮次的完整未删节回答，
直接从各轮盲测原始数据（docs/experiments/blind_rounds*.json）提取，
渲染成深色终端风格 PNG（PIL 渲染，非伪造屏幕截图）。

产出：
    docs/experiments/evolution.json   实录文本（含出处轮次）
    docs/experiments/evolution.png    终端风格"截图"

用法：.venv/Scripts/python tools/make_evolution.py
"""
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "docs" / "experiments"

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"  # 微软雅黑（Windows 自带）

# 5 道对照题：每题三个轮次（早期/中期/r18 收官）。
# file/q 指向盲测原始数据，swap 语义：true -> B=微调，false -> A=微调。
QUESTIONS = [
    {"operator": "阿米娅", "aspect": "共情",
     "rounds": [("r1", "blind_rounds.json", 1, "0.5B SFT+DPO"),
                ("r13", "blind_rounds_r13.json", 1, "4B 4-bit 初版"),
                ("r18", "blind_rounds_r18.json", 1, "4B 8-bit 收官")]},
    {"operator": "阿米娅", "aspect": "错误前提陷阱",
     "rounds": [("r1", "blind_rounds.json", 3, "0.5B SFT+DPO"),
                ("r13", "blind_rounds_r13.json", 3, "4B 4-bit 初版"),
                ("r18", "blind_rounds_r18.json", 3, "4B 8-bit 收官")]},
    {"operator": "凯尔希", "aspect": "人物关系",
     "rounds": [("r13", "blind_rounds_r13.json", 12, "4B 4-bit 初版"),
                ("r16", "blind_rounds_r16.json", 12, "4B 4-bit + 纠错迭代"),
                ("r18", "blind_rounds_r18.json", 12, "4B 8-bit 收官")]},
    {"operator": "凯尔希", "aspect": "错误前提陷阱",
     "rounds": [("r13", "blind_rounds_r13.json", 14, "4B 4-bit 初版"),
                ("r15", "blind_rounds_r15.json", 14, "4B 4-bit + 体检重采样"),
                ("r18", "blind_rounds_r18.json", 14, "4B 8-bit 收官")]},
    {"operator": "W", "aspect": "边界题",
     "rounds": [("r13", "blind_rounds_r13.json", 22, "4B 4-bit 初版"),
                ("r15", "blind_rounds_r15.json", 22, "4B 4-bit + 体检重采样"),
                ("r18", "blind_rounds_r18.json", 22, "4B 8-bit 收官")]},
]


def extract() -> list:
    """从盲测原始数据提取每题各轮次的微调侧完整回答。"""
    transcript = []
    for item in QUESTIONS:
        entry = {"operator": item["operator"], "aspect": item["aspect"],
                 "question": None, "answers": []}
        for round_name, fname, q_idx, stage in item["rounds"]:
            raw = json.loads((EXP / fname).read_text(encoding="utf-8"))
            rounds = raw["rounds"] if isinstance(raw, dict) and "rounds" in raw else raw
            q = rounds[q_idx - 1]
            assert q["operator"] == item["operator"], \
                f"{fname} 第 {q_idx} 题干员不符：{q['operator']} != {item['operator']}"
            tuned = q["B"] if q.get("swap") else q["A"]
            if entry["question"] is None:
                entry["question"] = q["question"]
            else:
                assert entry["question"] == q["question"], \
                    f"{round_name} 第 {q_idx} 题题干不一致"
            entry["answers"].append({"round": round_name, "stage": stage,
                                     "reply": tuned, "source": fname})
        transcript.append(entry)
    return transcript


def render_png(transcript: list, out_path: Path):
    """渲染成深色终端风格 PNG（与 conversation.png 同一风格）。"""
    font = ImageFont.truetype(FONT_PATH, 22)
    font_small = ImageFont.truetype(FONT_PATH, 16)

    C_USER, C_DIM = "#7ee787", "#8b949e"
    # 早期/中期/收官三色：橙 -> 紫 -> 蓝，直观体现时间推进
    C_STAGE = {"r1": "#f0883e", "r13": "#f0883e", "r15": "#d2a8ff",
               "r16": "#d2a8ff", "r18": "#79c0ff"}

    lines = [("同题对照实录 —— 微调模型完整回答（未删节，源数据 blind_rounds*.json）", C_DIM, font_small),
             ("=" * 72, C_DIM, font_small)]
    for i, item in enumerate(transcript, 1):
        lines.append((f"[题 {i}/5 · {item['operator']} · {item['aspect']}]", C_DIM, font_small))
        for seg in textwrap.wrap(f"博士：{item['question']}", width=46):
            lines.append((seg, C_USER, font))
        for ans in item["answers"]:
            lines.append((f"─ {ans['round']}（{ans['stage']}）", C_DIM, font_small))
            for seg in textwrap.wrap(f"{item['operator']}：{ans['reply']}", width=46):
                lines.append((seg, C_STAGE.get(ans["round"], "#79c0ff"), font))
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
    print(f"[实录] 截图已保存：{out_path}（{len(transcript)} 题 × 3 轮次）")


if __name__ == "__main__":
    transcript = extract()
    with open(EXP / "evolution.json", "w", encoding="utf-8") as f:
        json.dump(transcript, f, ensure_ascii=False, indent=2)
    render_png(transcript, EXP / "evolution.png")
