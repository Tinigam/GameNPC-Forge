# -*- coding: utf-8 -*-
"""
模块 2：模型与 tokenizer 加载、参数冻结

职责：
    - load_base_model()        加载基座模型（bf16 + CUDA，自动降级 CPU/fp32）
    - load_tokenizer()         加载 tokenizer（pad_token 兜底、左 padding）
    - freeze_base_except_lora() 冻结全部参数，仅解冻 LoRA 的 A/B
    - count_parameters()       统计参数量的辅助函数
"""

import torch

# transformers 仅用于 AutoModelForCausalLM / AutoTokenizer，
# 训练循环、LoRA、DPO 全部自行实现（不用 Trainer / TRL / peft）。
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_base_model(model_name: str = "Qwen/Qwen3-1.7B", device: str = None,
                    load_in_4bit: bool = False, load_in_8bit: bool = False):
    """加载基座因果语言模型。

    参数：
        model_name: HuggingFace 模型名或本地路径。
        device:     "cuda" / "cpu" / None（None 时自动检测）。
        load_in_4bit: True 时用 bitsandbytes nf4 量化加载（QLoRA 方案），
                    4B 模型显存从 ~8GB 降到 ~2.5GB，8GB 卡可训；
                    需要已安装 bitsandbytes（Windows 下 0.50+ 已可用）。
        load_in_8bit: True 时用 bitsandbytes int8 量化加载，
                    4B 模型约 4.2GB 显存；r16 判词后的对照实验专用——
                    验证 nf4 4-bit 是否为低频专名乱码/能天使爆炸的根因。
                    与 load_in_4bit 互斥，同时给 True 时优先 4bit。

    精度策略：
        CUDA 可用 -> bfloat16（1.7B 模型约 3.4GB 显存，4070 Laptop 8GB 够用）；
        CUDA 不可用 -> 降级为 CPU + float32 并打印警告（能跑，只是很慢）。

    显存不足（OOM）时抛出带中文建议的 RuntimeError。
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if (load_in_4bit or load_in_8bit) and device != "cuda":
        print("[模型] 警告：量化加载仅在 CUDA 下可用，已忽略 load_in_4bit/8bit。")
        load_in_4bit = load_in_8bit = False

    if device == "cuda":
        torch_dtype = torch.bfloat16
    else:
        torch_dtype = torch.float32
        print(f"[模型] 警告：未检测到 CUDA，将使用 CPU + float32 运行，"
              f"训练和推理会非常慢，建议在带 NVIDIA 显卡的机器上运行。")

    print(f"[模型] 正在加载基座模型 {model_name}（device={device}, dtype={torch_dtype}, "
          f"4bit={load_in_4bit}, 8bit={load_in_8bit}）...")
    try:
        kwargs = {"dtype": torch_dtype}  # transformers v5 已将 torch_dtype 更名为 dtype
        kwargs["attn_implementation"] = "sdpa"  # 显式钉死 SDPA，防止静默回退 eager（eager 慢 10-15%）
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",               # QLoRA 论文推荐的正态分布量化
                bnb_4bit_compute_dtype=torch.bfloat16,   # 前向计算精度
                bnb_4bit_use_double_quant=True,          # 量化常数再量化，再省一点显存
            )
            kwargs["device_map"] = device
        elif load_in_8bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=False,
            )
            kwargs["device_map"] = device
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    except torch.cuda.OutOfMemoryError as e:
        raise RuntimeError(
            f"[模型] 加载 {model_name} 时显存不足（OOM）。建议：\n"
            f"  1. 关闭其他占用显卡的程序（浏览器、游戏、其他训练进程）；\n"
            f"  2. 确认没有其他 python 进程占用 GPU（任务管理器 -> 性能 -> GPU）；\n"
            f"  3. 若仍然不够，换用更小的模型或开启 load_in_4bit。"
        ) from e
    except Exception as e:
        raise RuntimeError(
            f"[模型] 加载 {model_name} 失败：{e}\n"
            f"若是首次运行，请确认网络可访问 HuggingFace（或已提前下载到本地缓存）。"
        ) from e

    if not (load_in_4bit or load_in_8bit):
        # 量化模型已通过 device_map 上卡，再 .to() 会触发权重复制甚至报错
        model.to(device)
    return model


def load_tokenizer(model_name: str = "Qwen/Qwen3-1.7B"):
    """加载 tokenizer。

    两个细节：
        1. pad_token 兜底为 eos_token——Qwen 系列通常自带 pad_token，
           但兜底可以避免某些模型没有 pad_token 导致 padding 时报错。
        2. padding_side="left"——自回归生成（generate）要求左 padding，
           否则批量生成时新 token 的位置会错位。
           （训练时我们在 collate_fn 里手动做右 padding，不受此影响。）
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"[模型] 该 tokenizer 没有 pad_token，已用 eos_token 兜底。")
    tokenizer.padding_side = "left"
    return tokenizer


def count_parameters(model) -> tuple:
    """返回 (可训练参数量, 总参数量)。"""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def freeze_base_except_lora(model) -> None:
    """冻结模型的全部参数，只解冻名字中含 "lora_" 的参数（即 LoRA 的 A/B）。

    打印可训练参数量与总参数量的占比——LoRA 的卖点就是这个数字通常 <1%。
    """
    for name, param in model.named_parameters():
        param.requires_grad = "lora_" in name

    trainable, total = count_parameters(model)
    ratio = trainable / total * 100 if total else 0.0
    print(f"[模型] 参数冻结完成：可训练 {trainable:,} / 总 {total:,}（{ratio:.3f}%）")
    if trainable == 0:
        print(f"[模型] 警告：没有任何可训练参数！请确认已先调用 apply_lora()。")
