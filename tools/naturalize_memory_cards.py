# -*- coding: utf-8 -*-
"""记忆卡片事件名自然化（推理端修复，r20 消融判词之后、r21 之前执行）。

背景：训练数据的事件名已在 data/build_dataset.py 侧自然化
（见 docs/experiments/diagnosis_system_prompt_mismatch.md 衍生问题），
但 data/memories/*.json 的 event_name 仍是原始代号（"活动 act18d0 01"），
记忆注入会把代号带进推理时的 system prompt。

本脚本只做一件事：把卡片 event_name 改写为自然名（与训练数据同一映射）。
执行后必须重建向量索引（索引编码文本包含 event_name）：

    python tools/naturalize_memory_cards.py
    python -m src.memory.build_indices --memories-dir data/memories --index-dir data/memory_indices

注意：不要在消融实验（如 W2/r20）评测前执行——注入文本变化会成为对照外的变量。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))

from build_dataset import _natural_event_name  # noqa: E402  复用同一映射，避免两处映射表漂移


def main() -> int:
    mem_dir = ROOT / "data" / "memories"
    changed_total = 0
    for path in sorted(mem_dir.glob("*_memories.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        cards = data.get("cards", []) if isinstance(data, dict) else data
        changed = 0
        for card in cards:
            old = card.get("event_name", "")
            new = _natural_event_name(old)
            if new != old:
                card["event_name"] = new
                changed += 1
        if changed:
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print(f"{path.name}: {changed}/{len(cards)} 张卡片事件名已改写")
        changed_total += changed
    print(f"\n共改写 {changed_total} 张卡片。"
          "下一步：python -m src.memory.build_indices 重建索引。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
