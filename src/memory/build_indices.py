# -*- coding: utf-8 -*-
"""
模块 13 配套：批量构建记忆索引的 CLI 脚本

读取 data/memories/{key}_memories.json（记忆卡片，由数据侧 agent 生成），
为每个干员编码向量并保存到 data/memory_indices/。

用法：
    python -m src.memory.build_indices                      # 全部干员
    python -m src.memory.build_indices --operator amiya     # 只建某一个
    python -m src.memory.build_indices --memories-dir data/memories --index-dir data/memory_indices
"""

import argparse
import json
import sys
from pathlib import Path

# 同时支持 `python src/memory/build_indices.py` 与 `python -m src.memory.build_indices`
try:
    from src.memory.memory_store import MemoryStore, PROJECT_ROOT
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.memory.memory_store import MemoryStore, PROJECT_ROOT

DEFAULT_OPERATORS = ["amiya", "kaltsit", "silverash", "w", "exusiai"]


def _resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_cards(cards_path: Path) -> list:
    """读取 {key}_memories.json，兼容两种结构：
    - 顶层列表：[card, card, ...]
    - 顶层 dict 包裹：{"memories": [card, ...]} / {"operator_key": ..., "cards": [...]}
    """
    with open(cards_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        cards = data
    elif isinstance(data, dict):
        cards = data.get("memories") or data.get("cards") or []
    else:
        cards = []
    if not cards:
        raise ValueError(f"[建索引] {cards_path} 中没有记忆卡片。")
    return cards


def build_one(operator_key: str, memories_dir: Path, index_dir: Path,
              embedder_name: str) -> bool:
    """为单个干员构建索引，成功返回 True。"""
    cards_path = memories_dir / f"{operator_key}_memories.json"
    if not cards_path.exists():
        print(f"[建索引] 跳过 {operator_key}：找不到 {cards_path}"
              f"（记忆卡片可能还没生成）")
        return False
    cards = load_cards(cards_path)
    store = MemoryStore(operator_key, embedder_name=embedder_name)
    store.load_memories(cards)
    store.save(index_dir)
    return True


def main():
    parser = argparse.ArgumentParser(description="构建干员记忆向量索引")
    parser.add_argument("--operator", default=None,
                        help="只构建某一个干员（如 amiya）；不指定则处理全部 5 个")
    parser.add_argument("--memories-dir", default="data/memories",
                        help="记忆卡片目录（默认 data/memories）")
    parser.add_argument("--index-dir", default="data/memory_indices",
                        help="索引输出目录（默认 data/memory_indices）")
    parser.add_argument("--embedder", default="BAAI/bge-small-zh-v1.5",
                        help="嵌入模型（默认 BAAI/bge-small-zh-v1.5）")
    args = parser.parse_args()

    memories_dir = _resolve(args.memories_dir)
    index_dir = _resolve(args.index_dir)
    operators = [args.operator] if args.operator else DEFAULT_OPERATORS

    if not memories_dir.exists():
        print(f"[建索引] 记忆卡片目录不存在：{memories_dir}\n"
              f"请先等待数据侧生成 {{key}}_memories.json。")
        return 1

    ok, skipped = 0, 0
    for key in operators:
        try:
            if build_one(key, memories_dir, index_dir, args.embedder):
                ok += 1
            else:
                skipped += 1
        except (ValueError, json.JSONDecodeError) as e:
            print(f"[建索引] {key} 失败：{e}")
            skipped += 1

    print(f"\n[建索引] 完成：成功 {ok} 个，跳过/失败 {skipped} 个。索引目录：{index_dir}")
    return 0 if ok > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
