# -*- coding: utf-8 -*-
"""
模块 3：数据集与 batch 整理

数据契约（与数据构造模块约定）：
    SFT jsonl 每行：{"system": "...", "prompt": "...", "response": "..."}
    DPO jsonl 每行：{"system": "...", "prompt": "...", "chosen": "...", "rejected": "..."}

核心要点：
    训练目标是"只学 response"。做法是把序列拼成
        [prompt 部分 token] + [response 部分 token + eos]
    并在 labels 中把 prompt 段置为 -100（PyTorch 交叉熵会忽略 -100 位置），
    这样 loss 只对 response 段的 token 计算。
"""

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

# labels 中"不参与 loss 计算"的填充值（PyTorch CrossEntropyLoss 的默认 ignore_index）
IGNORE_INDEX = -100


def _read_jsonl(path) -> list:
    """读取 jsonl 文件为 dict 列表，带清晰的中文报错。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"[数据] 找不到数据文件：{path}\n"
            f"请先运行 `python data/build_dataset.py` 构造训练数据。"
        )
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue  # 跳过空行
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"[数据] {path} 第 {lineno} 行不是合法 JSON：{e}") from e
    if not rows:
        raise ValueError(f"[数据] 数据文件为空：{path}")
    return rows


def _encode_example(system: str, prompt: str, response: str, tokenizer, max_len: int,
                    history: list = None):
    """把一条 (system, [history], prompt, response) 编码成 (input_ids, labels)。

    步骤：
        1. 用 chat template 渲染 system（+ 可选 history 多轮上下文）+ user 两段，
           并追加 assistant 的开头标记（add_generation_prompt=True），
           得到"prompt 部分"的文本；
        2. response 部分 = response 文本 + eos；
        3. 两段分别 tokenize 后拼接；labels 中 prompt 段（含 history 全部内容）
           置 -100 —— 只对最终 response 计 loss；
        4. 整体截断到 max_len（截断会优先保住前面的 prompt，末尾 response
           被截掉的部分同样从 labels 里消失，这是可接受的取舍）。

    history 格式：[{"role": "user"/"assistant", "content": "..."}, ...]，
    为 None 时行为与旧版完全一致（system + user 两段）。
    """
    messages = [{"role": "system", "content": system}]
    if history:
        # 多轮样本：历史消息按序插入 system 与最终 prompt 之间
        messages.extend(history)
    messages.append({"role": "user", "content": prompt})

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,  # 以 "<|im_start|>assistant\n" 结尾，response 紧随其后
        enable_thinking=False,  # Qwen3 混合思考模型必须关闭，否则训练目标混入 <think> 段；
                              # Qwen2.5 模板不认识此变量会静默忽略，兼容旧基座
    )
    response_text = response + tokenizer.eos_token

    # add_special_tokens=False：chat template 文本里已经包含所有特殊标记，
    # 再让 tokenizer 自动加 BOS 之类的特殊 token 会重复。
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    response_ids = tokenizer(response_text, add_special_tokens=False)["input_ids"]

    input_ids = prompt_ids + response_ids
    # prompt 段 labels 置 -100 -> 只对 response 段计算 loss
    labels = [IGNORE_INDEX] * len(prompt_ids) + list(response_ids)

    input_ids = input_ids[:max_len]
    labels = labels[:max_len]
    return input_ids, labels


class SFTDataset(Dataset):
    """SFT 数据集：每行 {"system", "prompt", "response"}，
    可选 "history" 字段提供多轮上下文（[{"role", "content"}, ...]）。"""

    def __init__(self, jsonl_path, tokenizer, max_len: int = 512):
        self.rows = _read_jsonl(jsonl_path)
        self.tokenizer = tokenizer
        self.max_len = max_len
        print(f"[数据] 已加载 SFT 数据 {jsonl_path}：{len(self.rows)} 条")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        try:
            input_ids, labels = _encode_example(
                row["system"], row["prompt"], row["response"],
                self.tokenizer, self.max_len,
                history=row.get("history"),  # 可选多轮上下文；缺省时与旧行为一致
            )
        except KeyError as e:
            raise KeyError(f"[数据] SFT 数据缺少字段 {e}，"
                           f"每行应包含 system/prompt/response，问题行：{row}") from e
        return {"input_ids": input_ids, "labels": labels}


class DPODataset(Dataset):
    """DPO 数据集：每行 {"system", "prompt", "chosen", "rejected"}。

    __getitem__ 返回 chosen / rejected 两对 (input_ids, labels)，
    两者共享同一段 prompt（prompt 段 labels 均为 -100）。
    """

    def __init__(self, jsonl_path, tokenizer, max_len: int = 512):
        self.rows = _read_jsonl(jsonl_path)
        self.tokenizer = tokenizer
        self.max_len = max_len
        print(f"[数据] 已加载 DPO 数据 {jsonl_path}：{len(self.rows)} 对")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        try:
            chosen_ids, chosen_labels = _encode_example(
                row["system"], row["prompt"], row["chosen"],
                self.tokenizer, self.max_len,
            )
            rejected_ids, rejected_labels = _encode_example(
                row["system"], row["prompt"], row["rejected"],
                self.tokenizer, self.max_len,
            )
        except KeyError as e:
            raise KeyError(f"[数据] DPO 数据缺少字段 {e}，"
                           f"每行应包含 system/prompt/chosen/rejected，问题行：{row}") from e
        return {
            "chosen_input_ids": chosen_ids,
            "chosen_labels": chosen_labels,
            "rejected_input_ids": rejected_ids,
            "rejected_labels": rejected_labels,
        }


def sft_collate_fn(batch: list, pad_id: int) -> dict:
    """把一个 SFT batch 整理成等长张量（动态右 padding）。

    - input_ids      右侧补 pad_id
    - labels         右侧补 -100（padding 位置不参与 loss）
    - attention_mask 真实 token 为 1，padding 为 0

    训练用右 padding（与通常习惯一致）；左 padding 只在 generate 时需要，
    由 tokenizer 的 padding_side 负责，与这里互不影响。
    """
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids, labels, attention_mask = [], [], []
    for item in batch:
        pad_len = max_len - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_id] * pad_len)
        labels.append(item["labels"] + [IGNORE_INDEX] * pad_len)
        attention_mask.append([1] * len(item["input_ids"]) + [0] * pad_len)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


class LengthGroupedSampler(torch.utils.data.Sampler):
    """按长度分组采样（阶段二提速）：先按 token 长度排序样本，
    切成 batch_size 大小的桶，再随机打乱桶的顺序。

    同一个 batch 内样本长度接近，动态 padding 的浪费大幅减少
    （实测 SFT 样本均值 169 / 最长 356 token，随机 batch 的 padding
    浪费约一半）。每个 epoch 调用 __iter__ 时重新打乱桶序，
    保证 epoch 间 batch 组合不同；不保证与固定 seed 逐比特一致。
    """

    def __init__(self, lengths: list, batch_size: int, seed: int = None):
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed

    def __len__(self) -> int:
        return len(self.lengths)

    def __iter__(self):
        import random
        rng = random.Random(self.seed)  # seed=None：每次重新洗牌（默认行为）
        order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i])
        batches = [order[i:i + self.batch_size]
                   for i in range(0, len(order), self.batch_size)]
        # 只有最后一个桶可能不满 batch_size：先摘出来，洗完插回末尾。
        # 否则 DataLoader 按固定 batch_size 顺序消费时，短桶后面的桶会错位混组。
        tail = batches.pop() if len(batches[-1]) < self.batch_size else None
        rng.shuffle(batches)
        if tail:
            batches.append(tail)
        return iter([i for batch in batches for i in batch])


def dpo_collate_fn(batch: list, pad_id: int) -> dict:
    """把一个 DPO batch 整理成 2N 条序列：前 N 条是 chosen，后 N 条是 rejected。

    这样一次前向传播就能同时拿到 policy 对 chosen 和 rejected 的 logits，
    然后在 trainer 里按前后两半切开计算 DPO loss。
    """
    flat = []
    for item in batch:
        flat.append({"input_ids": item["chosen_input_ids"], "labels": item["chosen_labels"]})
    for item in batch:
        flat.append({"input_ids": item["rejected_input_ids"], "labels": item["rejected_labels"]})
    return sft_collate_fn(flat, pad_id)
