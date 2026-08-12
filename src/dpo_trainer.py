# -*- coding: utf-8 -*-
"""
模块 5：DPO 训练循环（不使用 TRL）

DPO（Direct Preference Optimization）直觉：
    对同一个 prompt，我们有一对回答：chosen（好）和 rejected（差）。
    DPO 直接优化"policy 模型相对参考模型，更偏爱 chosen 的程度"，loss 为：

        loss = -log σ( β · [ (logπ_θ(y_c|x) - logπ_ref(y_c|x))
                           - (logπ_θ(y_r|x) - logπ_ref(y_r|x)) ] )

    其中 π_θ 是当前训练的 policy，π_ref 是参考模型（本项目 = SFT 后、
    即关闭 LoRA 旁路的基座）。β 控制允许偏离参考模型的幅度。

参考模型零显存技巧（PLAN 风险 R4）：
    不加载第二份模型，而是在同一个模型上用 disable_lora() 上下文关掉
    LoRA 旁路做参考前向（配合 torch.no_grad），显存几乎零增加：

        with torch.no_grad(), disable_lora(model):
            ref_logits = model(**batch).logits

CLI：
    python src/dpo_trainer.py --config configs/dpo.yaml
    python src/dpo_trainer.py --config configs/dpo.yaml --operator amiya
"""

import argparse
import math
import shutil
import sys
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

# 同时支持 `python src/dpo_trainer.py` 与 `python -m src.dpo_trainer` 两种运行方式
try:
    from src.lora import apply_lora, disable_lora, load_lora, save_lora
    from src.model_utils import load_base_model, load_tokenizer, freeze_base_except_lora
    from src.data import DPODataset, dpo_collate_fn, IGNORE_INDEX, LengthGroupedSampler
except ImportError:
    from lora import apply_lora, disable_lora, load_lora, save_lora
    from model_utils import load_base_model, load_tokenizer, freeze_base_except_lora
    from data import DPODataset, dpo_collate_fn, IGNORE_INDEX, LengthGroupedSampler

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_OPERATORS = ["amiya", "kaltsit", "silverash", "w", "exusiai"]


def resolve_path(p) -> Path:
    """相对路径一律相对项目根目录解析。"""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(config_path) -> dict:
    """读取 yaml 配置，缺键时用默认值兜底，文件不存在则中文报错。"""
    config_path = resolve_path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"[配置] 找不到配置文件：{config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    cfg.setdefault("model_name", "Qwen/Qwen3-1.7B")
    cfg.setdefault("load_in_4bit", False)  # QLoRA 开关，须与 SFT 一致
    cfg.setdefault("load_in_8bit", False)  # 8-bit 对照实验开关，须与 SFT 一致
    cfg.setdefault("data_dir", "data/processed")
    cfg.setdefault("operators", DEFAULT_OPERATORS)
    cfg.setdefault("beta", 0.1)
    cfg.setdefault("lr", 5e-5)
    cfg.setdefault("epochs", 3)
    cfg.setdefault("batch_size", 2)
    cfg.setdefault("grad_accum", 8)
    cfg.setdefault("max_len", 512)
    cfg.setdefault("sft_adapter_dir", "checkpoints/lora")
    lora_cfg = cfg.get("lora") or {}
    lora_cfg.setdefault("r", 8)
    lora_cfg.setdefault("alpha", 16)
    lora_cfg.setdefault("dropout", 0.05)
    lora_cfg.setdefault("target_modules", ["q_proj", "v_proj"])
    cfg["lora"] = lora_cfg
    return cfg


def sequence_logprob(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """计算每条序列在 labels 指示位置上的总对数概率（SFT/DPO 共用）。

    因果语言模型的 logits[:, t] 是对位置 t+1 的预测，因此要先错一位：
        - logits 去掉最后一个位置，labels 去掉第一个位置；
        - 对 vocab 维做 log_softmax，再用 gather 取出 labels 对应 token 的概率；
        - labels == -100 的位置（prompt 段与 padding）掩掉后按序列求和。

    返回形状 (batch,)，每个元素是该条序列 response 段的总 logprob。
    """
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    log_probs = F.log_softmax(shift_logits, dim=-1)
    # gather 需要索引张量与输出同形；把 -100 临时换成 0 避免越界（之后会被掩掉）
    safe_labels = shift_labels.clamp(min=0).unsqueeze(-1)
    token_logprobs = log_probs.gather(dim=-1, index=safe_labels).squeeze(-1)

    mask = (shift_labels != IGNORE_INDEX).float()
    return (token_logprobs * mask).sum(dim=-1)


def dpo_loss_and_margin(policy_logps: torch.Tensor,
                        ref_logps: torch.Tensor,
                        beta: float):
    """由 policy / ref 在 2N 条序列（前 N chosen、后 N rejected）上的 logprob
    计算 DPO loss 与 reward margin。

    reward margin = (pol_c - ref_c) - (pol_r - ref_r) 的均值，
    它大于 0 且持续上升，说明模型越来越"偏好 chosen 胜过 rejected"。
    """
    n = policy_logps.size(0) // 2
    pol_c, pol_r = policy_logps[:n], policy_logps[n:]
    ref_c, ref_r = ref_logps[:n], ref_logps[n:]

    margin = (pol_c - ref_c) - (pol_r - ref_r)
    loss = -F.logsigmoid(beta * margin).mean()
    return loss, margin.detach().mean()


def train_one_operator(model, tokenizer, operator: str, cfg: dict, device: str) -> bool:
    """在 SFT adapter 基础上对单个干员做 DPO 训练。"""
    adapter_dir = resolve_path(cfg["sft_adapter_dir"]) / operator
    if not adapter_dir.exists():
        raise FileNotFoundError(
            f"[DPO][{operator}] 找不到 SFT adapter：{adapter_dir}\n"
            f"DPO 需要在 SFT 结果上继续训练，请先运行：\n"
            f"  python src/sft_trainer.py --config configs/sft.yaml --operator {operator}"
        )

    data_dir = resolve_path(cfg["data_dir"])
    train_path = data_dir / "by_operator" / f"dpo_{operator}_train.jsonl"
    train_set = DPODataset(train_path, tokenizer, max_len=cfg["max_len"])

    pad_id = tokenizer.pad_token_id
    collate = partial(dpo_collate_fn, pad_id=pad_id)
    # 阶段二提速：按长度分组采样（取 chosen/rejected 较长者为分组依据）
    train_lengths = [
        max(len(train_set[i]["chosen_input_ids"]), len(train_set[i]["rejected_input_ids"]))
        for i in range(len(train_set))
    ]
    sampler = LengthGroupedSampler(train_lengths, cfg["batch_size"])
    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"],
                              sampler=sampler, collate_fn=collate)

    # 断点续训：每个 epoch 结束把 adapter + 优化器状态写进 dpo_train_state.pt，
    # 进程被杀后重跑同一命令即可从上一个 epoch 边界继续。
    # sig 是关键超参签名——改了配置旧存档自动作废从头训，防止误续。
    state_file = adapter_dir / "dpo_train_state.pt"
    sig = {k: cfg.get(k) for k in ("model_name", "lr", "epochs", "batch_size",
                                   "grad_accum", "max_len", "beta",
                                   "load_in_4bit", "load_in_8bit")}
    resume_state = None
    if not cfg.get("_fresh") and state_file.exists():
        try:
            # 本地自产存档，weights_only=False 允许优化器状态里的 python 标量
            st = torch.load(state_file, map_location="cpu", weights_only=False)
            if st.get("sig") == sig:
                resume_state = st
        except Exception as e:
            print(f"[DPO][{operator}] 警告：存档读取失败（{e}），将从头训练。")
    if resume_state and resume_state.get("epoch", 0) >= cfg["epochs"]:
        print(f"[DPO][{operator}] 已完成全部 {cfg['epochs']} 个 epoch，跳过。"
              f"想从头重训请加 --fresh。")
        return True

    if resume_state:
        # 灌入存档里的半截 DPO 权重继续训
        load_lora(model, adapter_dir)
        start_epoch = resume_state["epoch"]
        print(f"[DPO][{operator}] 检测到存档，从 epoch {start_epoch + 1} 续训。")
    else:
        # 首次跑 DPO 前先备份 SFT adapter：DPO 的按 epoch 存档会覆盖
        # adapter.pt，没有备份的话，杀掉后想从头重跑 DPO 会误从半截
        # DPO 权重出发。备份已存在则说明上次中断过，先恢复 SFT 起点。
        src_adapter = adapter_dir / "adapter.pt"
        backup = adapter_dir / "adapter_sft_backup.pt"
        if not backup.exists() and src_adapter.exists():
            shutil.copy2(src_adapter, backup)
        elif backup.exists():
            shutil.copy2(backup, src_adapter)
        # 灌入该干员的 SFT adapter 权重作为 DPO 的起点
        load_lora(model, adapter_dir)
        start_epoch = 0

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg["lr"])
    if resume_state:
        optimizer.load_state_dict(resume_state["optimizer"])

    print(f"\n{'=' * 60}\n[DPO] 开始训练干员：{operator}"
          f"（{len(train_set)} 个偏好对，beta={cfg['beta']}）\n{'=' * 60}")

    model.train()
    global_step = 0
    for epoch in range(start_epoch, cfg["epochs"]):
        epoch_loss, epoch_margin, n_update = 0.0, 0.0, 0
        accum_loss, accum_margin, accum_count = 0.0, 0.0, 0

        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            # 前向只需要 input_ids / attention_mask；labels 单独传给 sequence_logprob，
            # 避免模型内部多算一次用不上的 CE loss
            model_inputs = {k: v for k, v in batch.items() if k != "labels"}

            # policy 前向（正常走 LoRA 旁路，需要梯度）
            policy_logps = sequence_logprob(model(**model_inputs).logits, batch["labels"])

            # 参考模型前向：同一模型关闭 LoRA 旁路 + 不计算梯度，显存几乎零增加
            with torch.no_grad(), disable_lora(model):
                ref_logps = sequence_logprob(model(**model_inputs).logits, batch["labels"])

            loss, margin = dpo_loss_and_margin(policy_logps, ref_logps, cfg["beta"])
            (loss / cfg["grad_accum"]).backward()

            accum_loss += loss.item()
            accum_margin += margin.item()
            accum_count += 1

            if step % cfg["grad_accum"] == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                n_update += 1
                epoch_loss += accum_loss / max(1, accum_count)
                epoch_margin += accum_margin / max(1, accum_count)
                accum_loss, accum_margin, accum_count = 0.0, 0.0, 0

                if global_step % 20 == 0:
                    print(f"[DPO][{operator}] epoch {epoch + 1} step {global_step}"
                          f"  loss={epoch_loss / max(1, n_update):.4f}"
                          f"  reward_margin={epoch_margin / max(1, n_update):.4f}")

        print(f"[DPO][{operator}] epoch {epoch + 1} 结束，"
              f"loss={epoch_loss / max(1, n_update):.4f}，"
              f"reward_margin={epoch_margin / max(1, n_update):.4f}")

        # 按 epoch 存档：adapter + 优化器状态，进程被杀也能从这里续训
        save_lora(model, adapter_dir)
        torch.save({"sig": sig, "epoch": epoch + 1,
                    "optimizer": optimizer.state_dict()}, state_file)

    # 保存覆盖回同一 adapter 目录（DPO 结果取代 SFT 结果；
    # 循环里每轮已存，最后再落一次确保完整）
    save_lora(model, adapter_dir)
    return True


def main():
    parser = argparse.ArgumentParser(description="GameNPC-Forge DPO 训练")
    parser.add_argument("--config", default="configs/dpo.yaml", help="配置文件路径")
    parser.add_argument("--operator", default=None,
                        help="只训练某一个干员（如 amiya）；不指定则训练配置里的全部干员")
    parser.add_argument("--fresh", action="store_true",
                        help="忽略断点存档，从 SFT adapter 从头重训（默认自动续训）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["_fresh"] = args.fresh
    operators = [args.operator] if args.operator else cfg["operators"]
    unknown = [op for op in operators if op not in DEFAULT_OPERATORS]
    if unknown:
        print(f"[配置] 警告：干员 key {unknown} 不在已知列表 {DEFAULT_OPERATORS} 中，将照常尝试训练。")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = load_tokenizer(cfg["model_name"])
    model = load_base_model(cfg["model_name"], device, load_in_4bit=cfg["load_in_4bit"],
                            load_in_8bit=cfg["load_in_8bit"])
    lora_cfg = cfg["lora"]
    apply_lora(model,
               target_modules=tuple(lora_cfg["target_modules"]),
               r=lora_cfg["r"], alpha=lora_cfg["alpha"], dropout=lora_cfg["dropout"])
    freeze_base_except_lora(model)

    for operator in operators:
        try:
            train_one_operator(model, tokenizer, operator, cfg, device)
        except torch.cuda.OutOfMemoryError:
            if device == "cuda":
                torch.cuda.empty_cache()
            print(f"\n[DPO][{operator}] 显存不足（OOM），已跳过该干员。建议：\n"
                  f"  1. 在 {args.config} 中把 batch_size 调到 1，或调大 grad_accum 保持等效 batch；\n"
                  f"  2. 把 max_len 调小（如 256）；\n"
                  f"  3. 关闭其他占用显卡的程序后重试：\n"
                  f"     python src/dpo_trainer.py --config {args.config} --operator {operator}\n")
        except (FileNotFoundError, ValueError, KeyError, RuntimeError) as e:
            print(f"\n[DPO][{operator}] 数据或配置问题，已跳过：{e}\n")

    print("\n[DPO] 全部干员处理完毕。")


if __name__ == "__main__":
    sys.exit(main())
