# -*- coding: utf-8 -*-
"""
模块 4：SFT 训练循环（不使用 HF Trainer / peft）

流程：
    1. 读 configs/sft.yaml；
    2. 加载一次基座模型 + tokenizer，apply_lora 一次；
    3. 依次对每个干员：reset_lora_parameters() 重置 A/B ->
       AdamW（只优化 lora 参数）+ warmup/cosine 学习率 ->
       训练循环 forward -> CE loss -> backward -> 梯度裁剪 -> step ->
       每个 epoch 计算 val loss -> 保存 adapter 到 checkpoints/lora/{key}/。

多干员共用一份基座的取舍说明：
    apply_lora 是"原地替换"，替换后无法直接恢复原 Linear 来给下一个干员
    用一份全新的 LoRA。但 LoRA 的可训练部分只有 A/B 两个小矩阵，基座权重
    始终冻结不变，所以"换 adapter"等价于"把 A/B 重置回初始值"——
    reset_lora_parameters() 做的正是这件事。这样基座只加载一次，
    比每个干员重新 load 一次模型省时，也比 deepcopy 整模型省显存。

CLI：
    python src/sft_trainer.py --config configs/sft.yaml
    python src/sft_trainer.py --config configs/sft.yaml --operator amiya
"""

import argparse
import math
import sys
from functools import partial
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

# 同时支持两种运行方式：
#   python src/sft_trainer.py ...   （sys.path 含 src/，用平级导入）
#   python -m src.sft_trainer ...   （sys.path 含项目根，用包导入）
try:
    from src.lora import apply_lora, reset_lora_parameters, save_lora, load_lora
    from src.model_utils import load_base_model, load_tokenizer, freeze_base_except_lora
    from src.data import SFTDataset, sft_collate_fn, LengthGroupedSampler
except ImportError:
    from lora import apply_lora, reset_lora_parameters, save_lora, load_lora
    from model_utils import load_base_model, load_tokenizer, freeze_base_except_lora
    from data import SFTDataset, sft_collate_fn, LengthGroupedSampler

# 项目根目录（本文件在 src/ 下，上一级即根），用于把配置里的相对路径
# 解析成绝对路径，保证从任何工作目录运行都能找到数据。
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

    # 默认值与 configs/sft.yaml 中的注释保持一致
    cfg.setdefault("model_name", "Qwen/Qwen3-1.7B")
    cfg.setdefault("load_in_4bit", False)  # QLoRA 开关：4B 模型配 configs/sft_4b.yaml 使用
    cfg.setdefault("load_in_8bit", False)  # 8-bit 对照实验开关（configs/sft_4b_8bit.yaml）
    cfg.setdefault("data_dir", "data/processed")
    cfg.setdefault("operators", DEFAULT_OPERATORS)
    cfg.setdefault("lr", 1e-4)
    cfg.setdefault("epochs", 3)
    cfg.setdefault("batch_size", 4)
    cfg.setdefault("grad_accum", 4)
    cfg.setdefault("max_len", 512)
    cfg.setdefault("warmup_ratio", 0.03)
    cfg.setdefault("output_dir", "checkpoints/lora")
    lora_cfg = cfg.get("lora") or {}
    lora_cfg.setdefault("r", 8)
    lora_cfg.setdefault("alpha", 16)
    lora_cfg.setdefault("dropout", 0.05)
    lora_cfg.setdefault("target_modules", ["q_proj", "v_proj"])
    cfg["lora"] = lora_cfg
    return cfg


def build_scheduler(optimizer, total_steps: int, warmup_ratio: float):
    """线性 warmup + 余弦衰减的学习率调度（lambda 实现，不依赖外部调度器）。

    前 warmup_steps 步：lr 从 0 线性升到设定值；
    之后：按余弦曲线从设定值衰减到接近 0。
    """
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate(model, val_loader, device) -> float:
    """在验证集上算平均 loss（只前向，不反传）。"""
    model.eval()
    total_loss, total_batches = 0.0, 0
    for batch in val_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        total_loss += outputs.loss.item()
        total_batches += 1
    model.train()
    return total_loss / max(1, total_batches)


def train_one_operator(model, tokenizer, operator: str, cfg: dict, device: str) -> bool:
    """训练单个干员的 LoRA adapter。返回是否成功完成。"""
    data_dir = resolve_path(cfg["data_dir"])
    train_path = data_dir / "by_operator" / f"sft_{operator}_train.jsonl"
    val_path = data_dir / "by_operator" / f"sft_{operator}_val.jsonl"

    train_set = SFTDataset(train_path, tokenizer, max_len=cfg["max_len"])
    val_set = SFTDataset(val_path, tokenizer, max_len=cfg["max_len"])

    pad_id = tokenizer.pad_token_id
    collate = partial(sft_collate_fn, pad_id=pad_id)
    # 阶段二提速：按长度分组采样，batch 内长度接近、padding 浪费大减。
    # 长度统计要把每条样本编码一次（~200 条，秒级），只在训练启动时做一次。
    train_lengths = [len(train_set[i]["input_ids"]) for i in range(len(train_set))]
    sampler = LengthGroupedSampler(train_lengths, cfg["batch_size"])
    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"],
                              sampler=sampler, collate_fn=collate)
    val_loader = DataLoader(val_set, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate)

    out_dir = resolve_path(cfg["output_dir"]) / operator
    state_file = out_dir / "train_state.pt"

    # 断点续训：每个 epoch 结束把 adapter + 优化器/调度器状态写进 state_file，
    # 进程被杀后重跑同一命令即可从上一个 epoch 边界继续。
    # sig 是关键超参签名——改了配置（lr/epochs/量化方式等）签名对不上，
    # 旧存档自动作废从头训，防止误续。
    sig = {k: cfg.get(k) for k in ("model_name", "lr", "epochs", "batch_size",
                                   "grad_accum", "max_len", "load_in_4bit", "load_in_8bit")}
    resume_state = None
    if not cfg.get("_fresh") and state_file.exists():
        try:
            # 本地自产存档，weights_only=False 允许优化器状态里的 python 标量
            st = torch.load(state_file, map_location="cpu", weights_only=False)
            if st.get("sig") == sig:
                resume_state = st
        except Exception as e:
            print(f"[SFT][{operator}] 警告：存档读取失败（{e}），将从头训练。")
    if resume_state and resume_state.get("epoch", 0) >= cfg["epochs"]:
        print(f"[SFT][{operator}] 已完成全部 {cfg['epochs']} 个 epoch，跳过。"
              f"想从头重训请加 --fresh。")
        return True

    # 每个干员训练前把 A/B 重置回初始状态（A kaiming / B 零），
    # 相当于换上一个全新 adapter，基座权重始终冻结不动；
    # 断点续训时改为灌入存档里的半截权重。
    if resume_state:
        load_lora(model, out_dir)
        start_epoch = resume_state["epoch"]
        print(f"[SFT][{operator}] 检测到存档，从 epoch {start_epoch + 1} 续训。")
    else:
        reset_lora_parameters(model)
        start_epoch = 0

    # 只把可训练参数（即 lora_A / lora_B）交给优化器
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg["lr"])

    steps_per_epoch = math.ceil(len(train_loader) / cfg["grad_accum"])
    total_steps = steps_per_epoch * cfg["epochs"]
    scheduler = build_scheduler(optimizer, total_steps, cfg["warmup_ratio"])
    if resume_state:
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])

    print(f"\n{'=' * 60}\n[SFT] 开始训练干员：{operator}"
          f"（train {len(train_set)} 条 / val {len(val_set)} 条，"
          f"预计 {total_steps} 个优化步）\n{'=' * 60}")

    model.train()
    global_step = start_epoch * steps_per_epoch  # 仅用于打印进度的计数器
    accum_loss = 0.0     # 一个累积窗口内的 loss 合计（用于打印）
    accum_count = 0

    for epoch in range(start_epoch, cfg["epochs"]):
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}

            # 前向：labels 传入后模型内部自动算交叉熵（prompt 段已置 -100，不参与）。
            # 除以 grad_accum：把梯度平均到每个小 batch，累积后才等价于大 batch。
            loss = model(**batch).loss / cfg["grad_accum"]
            loss.backward()
            accum_loss += loss.item()
            accum_count += 1

            # 累积够 grad_accum 个小 batch 才真正更新一次参数
            if step % cfg["grad_accum"] == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)  # 梯度裁剪防爆
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 20 == 0:
                    avg_loss = accum_loss / max(1, accum_count)
                    lr_now = scheduler.get_last_lr()[0]
                    print(f"[SFT][{operator}] epoch {epoch + 1} step {global_step}/{total_steps}"
                          f"  loss={avg_loss:.4f}  lr={lr_now:.2e}")
                    accum_loss, accum_count = 0.0, 0

        # 每个 epoch 结束算一次验证集 loss，用于观察过拟合
        val_loss = evaluate(model, val_loader, device)
        print(f"[SFT][{operator}] epoch {epoch + 1} 结束，val_loss={val_loss:.4f}")

        # 按 epoch 存档：adapter + 优化器/调度器状态，进程被杀也能从这里续训
        save_lora(model, out_dir)
        torch.save({"sig": sig, "epoch": epoch + 1,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "val_loss": val_loss}, state_file)

    # 保存该干员的 adapter（循环里每轮已存，最后再落一次确保完整）
    save_lora(model, out_dir)
    return True


def main():
    parser = argparse.ArgumentParser(description="GameNPC-Forge SFT 训练（LoRA 微调）")
    parser.add_argument("--config", default="configs/sft.yaml", help="配置文件路径")
    parser.add_argument("--operator", default=None,
                        help="只训练某一个干员（如 amiya）；不指定则训练配置里的全部干员")
    parser.add_argument("--fresh", action="store_true",
                        help="忽略断点存档，从头重训（默认自动续训）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["_fresh"] = args.fresh
    operators = [args.operator] if args.operator else cfg["operators"]
    unknown = [op for op in operators if op not in DEFAULT_OPERATORS]
    if unknown:
        print(f"[配置] 警告：干员 key {unknown} 不在已知列表 {DEFAULT_OPERATORS} 中，将照常尝试训练。")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 基座 + tokenizer 只加载一次；apply_lora 也只做一次，
    # 之后每个干员通过 reset_lora_parameters 复用同一套 LoRA 结构。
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
            # 单个干员 OOM 不应中断整个训练流程：清理显存后跳到下一个干员
            if device == "cuda":
                torch.cuda.empty_cache()
            print(f"\n[SFT][{operator}] 显存不足（OOM），已跳过该干员。建议：\n"
                  f"  1. 在 {args.config} 中把 batch_size 调小（如 2 或 1），或调大 grad_accum 保持等效 batch；\n"
                  f"  2. 把 max_len 调小（如 256）；\n"
                  f"  3. 关闭其他占用显卡的程序后重试：\n"
                  f"     python src/sft_trainer.py --config {args.config} --operator {operator}\n")
        except (FileNotFoundError, ValueError, KeyError) as e:
            print(f"\n[SFT][{operator}] 数据或配置问题，已跳过：{e}\n")

    print("\n[SFT] 全部干员处理完毕。")


if __name__ == "__main__":
    sys.exit(main())
