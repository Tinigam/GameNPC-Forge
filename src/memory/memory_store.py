# -*- coding: utf-8 -*-
"""
模块 13：记忆存储与检索（MemoryStore）

职责：
    把某个干员的记忆卡片（data/memories/{key}_memories.json）编码成向量，
    用 numpy 计算 cosine 相似度做检索。每干员只有 5-15 条记忆，
    规模太小，没必要上 FAISS，numpy 暴力点积即可（向量已 L2 归一化，
    点积 = cosine 相似度）。

记忆卡片 schema（与数据侧约定）：
    event_id / event_name / memory_summary / emotional_tags / related_people /
    key_quotes / impact_on_character / emotional_intensity / source_count / draft

向量索引持久化：
    save(index_dir)  -> {index_dir}/{key}.npy（向量矩阵）+ {key}_meta.json（卡片列表）
    load(index_dir)  -> 类方法，读回向量与卡片，**不需要**重新加载 embedder
                        （加载后的 store 直接可 retrieve，只有 encode 新文本才懒加载模型）
"""

import json
from pathlib import Path

import numpy as np

# 项目根目录（本文件在 src/memory/ 下，上两级即根），用于解析相对路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _resolve(p) -> Path:
    """相对路径一律相对项目根目录解析。"""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


class MemoryStore:
    """单个干员的记忆向量库：编码、检索、持久化。"""

    def __init__(self, operator_key: str, embedder_name: str = "BAAI/bge-small-zh-v1.5"):
        self.operator_key = operator_key
        self.embedder_name = embedder_name
        self._embedder = None        # sentence-transformers 模型，懒加载
        self.cards = []              # 记忆卡片 dict 列表，与 self.vectors 行一一对应
        self.vectors = None          # (N, dim) float32 矩阵，已 L2 归一化

    # ---------------- 嵌入模型（懒加载） ----------------

    def _get_embedder(self):
        """第一次需要编码时才加载嵌入模型（首次会从 HuggingFace 下载 ~100MB）。"""
        if self._embedder is None:
            print(f"[记忆] 正在加载嵌入模型 {self.embedder_name}"
                  f"（首次运行需下载约 100MB，请稍候）...")
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self.embedder_name)
        return self._embedder

    def _encode(self, texts) -> np.ndarray:
        """编码一批文本并 L2 归一化，返回 (N, dim) float32 矩阵。"""
        embedder = self._get_embedder()
        vecs = embedder.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,  # 归一化后点积即 cosine 相似度
        )
        return np.asarray(vecs, dtype=np.float32)

    # ---------------- 建库 ----------------

    @staticmethod
    def card_to_text(card: dict) -> str:
        """把一张卡片拼成用于编码的文本：事件名 + 摘要 + 相关人物。"""
        related = card.get("related_people") or []
        if not isinstance(related, (list, tuple)):
            related = [str(related)]
        return (f"{card.get('event_name', '')}。{card.get('memory_summary', '')}。"
                f"相关人物：{','.join(str(p) for p in related)}")

    def load_memories(self, cards: list) -> int:
        """编码全部记忆卡片，构建内存中的向量矩阵。返回卡片数。"""
        if not cards:
            raise ValueError(f"[记忆] 干员 {self.operator_key} 没有任何记忆卡片，无法建库。")
        self.cards = list(cards)
        texts = [self.card_to_text(c) for c in self.cards]
        self.vectors = self._encode(texts)
        print(f"[记忆] 干员 {self.operator_key} 已编码 {len(self.cards)} 条记忆"
              f"（向量维度 {self.vectors.shape[1]}）")
        return len(self.cards)

    # ---------------- 检索 ----------------

    def retrieve(self, query: str, top_k: int = 2, threshold: float = 0.4) -> list:
        """按 cosine 相似度检索与 query 最相关的记忆。

        返回 [{**card, "score": float}, ...]，按分数降序，只含 >= threshold 的命中。
        库为空或全部低于阈值时返回空列表（调用方据此走"无记忆"逻辑）。
        阈值经验值：bge-small-zh 对本数据相关查询得分约 0.4-0.5、无关查询 <0.4，
        默认 0.4 是按真实索引实测下调后的值（初版 0.5 会导致相关查询零命中）。
        """
        if self.vectors is None or len(self.cards) == 0:
            return []
        q = self._encode([query])                       # (1, dim)
        scores = (self.vectors @ q[0])                  # (N,)，归一化向量点积 = cosine
        # 分数降序取前 top_k，再按阈值过滤
        order = np.argsort(-scores)[:top_k]
        hits = []
        for idx in order:
            score = float(scores[idx])
            if score >= threshold:
                hits.append({**self.cards[idx], "score": score})
        return hits

    # ---------------- 持久化 ----------------

    def save(self, index_dir) -> Path:
        """把向量矩阵和卡片元信息存到 index_dir：
        {key}.npy（(N, dim) float32）+ {key}_meta.json（卡片列表 + 维度信息）。"""
        if self.vectors is None:
            raise RuntimeError(f"[记忆] 干员 {self.operator_key} 尚未 load_memories()，无可保存内容。")
        index_dir = _resolve(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

        np.save(index_dir / f"{self.operator_key}.npy", self.vectors)
        meta = {
            "operator_key": self.operator_key,
            "embedder_name": self.embedder_name,
            "count": len(self.cards),
            "dim": int(self.vectors.shape[1]),
            "cards": self.cards,
        }
        with open(index_dir / f"{self.operator_key}_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"[记忆] 干员 {self.operator_key} 的索引已保存到 {index_dir}")
        return index_dir

    @classmethod
    def load(cls, index_dir, operator_key: str,
             embedder_name: str = "BAAI/bge-small-zh-v1.5") -> "MemoryStore":
        """从 index_dir 读回向量与卡片（不加载 embedder，retrieve 时才懒加载）。"""
        index_dir = _resolve(index_dir)
        npy_path = index_dir / f"{operator_key}.npy"
        meta_path = index_dir / f"{operator_key}_meta.json"
        if not npy_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"[记忆] 找不到干员 {operator_key} 的记忆索引：{npy_path} / {meta_path}\n"
                f"请先运行 `python -m src.memory.build_indices` 构建索引。"
            )

        store = cls(operator_key, embedder_name=embedder_name)
        store.vectors = np.load(npy_path).astype(np.float32)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        store.cards = meta.get("cards", [])
        if len(store.cards) != store.vectors.shape[0]:
            raise ValueError(
                f"[记忆] 索引损坏：{operator_key} 的卡片数（{len(store.cards)}）"
                f"与向量行数（{store.vectors.shape[0]}）不一致，请重建索引。"
            )
        # 以 meta 里记录的 embedder 为准（建索引和检索必须用同一个模型）
        store.embedder_name = meta.get("embedder_name", embedder_name)
        return store

    # ---------------- 便捷查询 ----------------

    def __len__(self) -> int:
        return len(self.cards)


if __name__ == "__main__":
    # ==================== 自测：假卡片 -> 建库 -> save/load -> retrieve ====================
    # 用项目内临时目录，测完即删，不污染 data/memory_indices/。
    import shutil
    import tempfile

    fake_cards = [
        {
            "event_id": "fake_001",
            "event_name": "切尔诺伯格营救行动",
            "memory_summary": "阿米娅带领罗德岛小队深入切尔诺伯格，在整合运动的包围中救出了沉睡的博士，"
                              "这是她第一次以领袖身份指挥大规模行动。",
            "emotional_tags": ["紧张", "坚定"],
            "related_people": ["博士", "杜宾", "ACE"],
            "key_quotes": ["博士，请握紧我的手。"],
            "impact_on_character": "确立了阿米娅作为罗德岛领袖的责任感",
            "emotional_intensity": 0.9,
            "source_count": 12,
            "draft": False,
        },
        {
            "event_id": "fake_002",
            "event_name": "ACE 的牺牲",
            "memory_summary": "ACE 为了掩护阿米娅和博士撤退，独自留下阻挡整合运动的追兵，最终战死。"
                              "这件事成为阿米娅心中长久的伤痛。",
            "emotional_tags": ["悲痛", "愧疚"],
            "related_people": ["ACE", "博士"],
            "key_quotes": ["活下去，阿米娅。"],
            "impact_on_character": "让阿米娅更加珍视同伴，也更害怕失去",
            "emotional_intensity": 1.0,
            "source_count": 8,
            "draft": False,
        },
        {
            "event_id": "fake_003",
            "event_name": "罗德岛本舰的日常",
            "memory_summary": "没有任务的日子里，阿米娅会在甲板上拉小提琴，博士偶尔会坐在一旁安静地听。",
            "emotional_tags": ["平静", "温馨"],
            "related_people": ["博士"],
            "key_quotes": ["博士想听什么曲子呢？"],
            "impact_on_character": "展现阿米娅在领袖身份之外的普通少女一面",
            "emotional_intensity": 0.3,
            "source_count": 3,
            "draft": False,
        },
    ]

    tmp_dir = Path(tempfile.mkdtemp(prefix="memtest_", dir=PROJECT_ROOT))
    try:
        store = MemoryStore("amiya")
        store.load_memories(fake_cards)
        store.save(tmp_dir)

        # 重新读回（不依赖原对象），验证持久化往返
        store2 = MemoryStore.load(tmp_dir, "amiya")
        assert len(store2) == 3
        assert np.allclose(store.vectors, store2.vectors, atol=1e-6)

        # 语义检索：问 ACE 的事，应命中 fake_002；问小提琴，应命中 fake_003
        hits = store2.retrieve("ACE 大哥是怎么牺牲的？", top_k=2, threshold=0.3)
        assert hits and hits[0]["event_id"] == "fake_002", f"检索结果不符：{[h['event_id'] for h in hits]}"
        assert all("score" in h for h in hits)

        hits2 = store2.retrieve("你平时喜欢拉小提琴吗", top_k=2, threshold=0.3)
        assert hits2 and hits2[0]["event_id"] == "fake_003", f"检索结果不符：{[h['event_id'] for h in hits2]}"

        # 高阈值下无关问题应无命中
        hits3 = store2.retrieve("今天食堂的饭菜怎么样", top_k=2, threshold=0.95)
        assert hits3 == [], f"高阈值下不应命中：{hits3}"

        print("[自测] memory_store.py 全部断言通过。")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
