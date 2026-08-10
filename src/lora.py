# -*- coding: utf-8 -*-
"""
模块 1：手写 LoRA（Low-Rank Adaptation）

LoRA 的核心思想：
    预训练模型的权重矩阵 W 已经非常庞大，全量微调代价高昂。
    LoRA 冻结原始 W，只为它学习一个"低秩修正量" ΔW = B @ A，
    其中 A 的形状是 (r, in_features)，B 的形状是 (out_features, r)，
    r（rank）远小于原始维度（如 r=8），因此可训练参数量不到原来的 1%。

    前向计算从  y = Wx  变为  y = Wx + scaling * B(A(x))，scaling = alpha / r。

本文件不依赖 transformers，可以在任意 nn.Module 上工作。
"""

import copy
import json
import math
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """包装一个普通的 nn.Linear，为其增加 LoRA 低秩旁路。

    结构：
        - self.linear  : 原始线性层（深拷贝而来，权重与 bias 全部冻结）
        - self.lora_A  : (r, in_features)，降维矩阵，kaiming 初始化
        - self.lora_B  : (out_features, r)，升维矩阵，零初始化
        - self.scaling : alpha / r，缩放系数
        - self.dropout : 作用在旁路输入上的 dropout，防止小数据过拟合
        - self.enabled : 旁路开关。False 时前向等价于原始线性层
                         （DPO 训练时用它把同一个模型当作"参考模型"，省一份显存）

    为什么 B 要零初始化？
        初始化后 B @ A = 0，旁路输出为 0，模型在训练起点上与原模型完全等价，
        训练从"无扰动"状态平滑开始。
    """

    def __init__(self, linear: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA 的 rank 必须为正整数，收到 r={r}")

        # 深拷贝原线性层：这样修改/冻结副本不会影响外面可能持有的原对象。
        self.linear = copy.deepcopy(linear)
        # 冻结基座权重与偏置——LoRA 只训练 A、B 两个小矩阵。
        for p in self.linear.parameters():
            p.requires_grad = False

        in_features = linear.in_features
        out_features = linear.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # A/B 矩阵与原权重保持相同的 dtype / device（例如 bf16 + CUDA）。
        # 例外：4-bit 量化层（QLoRA）的 weight 是 uint8 容器，前向计算实际在
        # bf16 上进行，因此 A/B 必须显式用 bf16，否则 matmul 直接报 dtype 错误。
        weight = linear.weight
        dtype = weight.dtype if weight.dtype in (torch.float16, torch.bfloat16, torch.float32) \
            else torch.bfloat16
        self.lora_A = nn.Parameter(torch.empty(r, in_features, dtype=dtype, device=weight.device))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r, dtype=dtype, device=weight.device))
        # kaiming 初始化 A（B 已经是零，配合零初始化 B 保证 ΔW = 0）。
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.dropout = nn.Dropout(dropout)
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """y = Wx + b（冻结部分） + scaling * dropout(x) @ A.T @ B.T（可训练旁路）

        注意 A/B 是 nn.Parameter 而非 nn.Linear，因此用矩阵乘法计算：
        A 的形状 (r, in)，x @ A.T → (..., r)；B 的形状 (out, r)，再 @ B.T → (..., out)。
        """
        result = self.linear(x)
        if self.enabled:
            result = result + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return result

    def extra_repr(self) -> str:
        return (f"in={self.linear.in_features}, out={self.linear.out_features}, "
                f"r={self.r}, alpha={self.alpha}, scaling={self.scaling:.4f}, enabled={self.enabled}")


def apply_lora(model: nn.Module,
               target_modules=("q_proj", "v_proj"),
               r: int = 8,
               alpha: float = 16.0,
               dropout: float = 0.05) -> int:
    """遍历 model 的所有子模块，把名字以 target_modules 中任一字符串结尾的
    nn.Linear 原地替换为 LoRALinear，并正确挂回父模块。

    返回替换掉的层数。重复调用是安全的：已被替换的 LoRALinear 不再是
    nn.Linear，不会被二次包装。

    注意：该函数不可逆——原始 Linear 被 LoRALinear 内部的深拷贝取代，
    因此"为多个干员各训一个 adapter"的正确做法是：
    apply_lora 只调用一次，每个干员训练前用 reset_lora_parameters() 重置
    A/B，训练后用 save_lora() 存出该干员的 adapter。
    """
    # 先收集目标（不能在遍历 named_modules 的同时替换，会破坏迭代器）。
    targets = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and not isinstance(module, LoRALinear):
            if any(name.endswith(t) for t in target_modules):
                targets.append(name)

    if not targets:
        print(f"[LoRA] 警告：没有找到任何名字以 {target_modules} 结尾的 nn.Linear，"
              f"请检查 target_modules 是否与模型结构匹配。")
        return 0

    # 用 {名字: 模块} 字典快速定位父模块，比逐级 getattr 更稳健
    # （可以正确处理 ModuleList 的 "0"、"1" 这类数字路径段）。
    module_dict = dict(model.named_modules())
    for name in targets:
        parent_name, _, child_name = name.rpartition(".")
        parent = module_dict[parent_name] if parent_name else model
        original = module_dict[name]
        setattr(parent, child_name, LoRALinear(original, r=r, alpha=alpha, dropout=dropout))

    print(f"[LoRA] 已向 {len(targets)} 个线性层注入 LoRA（target={list(target_modules)}, r={r}, alpha={alpha}）")
    return len(targets)


def iter_lora_modules(model: nn.Module):
    """生成器：产出模型中所有 (名字, LoRALinear) 对，供内部各函数复用。"""
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            yield name, module


@contextmanager
def disable_lora(model: nn.Module):
    """上下文管理器：临时关闭所有 LoRA 旁路，退出时恢复原状态。

    用途（DPO 训练的关键技巧）：
        参考模型 π_ref 就是"没有 LoRA 修正的基座模型"。与其再加载一份
        完整模型（额外占用 ~1.2GB 显存），不如在同一个模型上关掉旁路
        做一次前向，显存开销几乎为零：

            with torch.no_grad(), disable_lora(model):
                ref_logits = model(**batch).logits
    """
    modules = list(iter_lora_modules(model))
    old_states = [m.enabled for _, m in modules]
    try:
        for _, m in modules:
            m.enabled = False
        yield model
    finally:
        for (_, m), old in zip(modules, old_states):
            m.enabled = old


def reset_lora_parameters(model: nn.Module) -> int:
    """把所有 LoRALinear 的 A 重新 kaiming 初始化、B 重新置零。

    用于"一个模型轮流训练多个干员的 adapter"：每个干员开训前调用一次，
    即可从干净起点重新训练，而无需重新加载基座模型。
    返回被重置的层数。
    """
    count = 0
    for _, m in iter_lora_modules(model):
        nn.init.kaiming_uniform_(m.lora_A, a=math.sqrt(5))
        nn.init.zeros_(m.lora_B)
        m.enabled = True
        count += 1
    return count


def save_lora(model: nn.Module, path) -> None:
    """只保存 LoRA 的 A/B 权重（每个 adapter 仅几 MB），而不是整个模型。

    目录结构：
        {path}/adapter.pt          —— {模块名.lora_A.weight: tensor, ...} 的 state_dict
        {path}/adapter_config.json —— r / alpha / dropout / target_modules 等元信息
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    state_dict = {}
    meta = None
    for name, m in iter_lora_modules(model):
        state_dict[f"{name}.lora_A.weight"] = m.lora_A.detach().cpu()
        state_dict[f"{name}.lora_B.weight"] = m.lora_B.detach().cpu()
        if meta is None:
            meta = {
                "r": m.r,
                "alpha": m.alpha,
                "scaling": m.scaling,
                # 从模块名推断 target_modules 仅供人阅读，加载时不依赖它。
                "target_modules": sorted({n.rsplit(".", 1)[-1] for n, _ in iter_lora_modules(model)}),
            }

    if not state_dict:
        raise RuntimeError("[LoRA] 模型中没有任何 LoRALinear，无法保存。请先调用 apply_lora()。")

    torch.save(state_dict, path / "adapter.pt")
    with open(path / "adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[LoRA] adapter 已保存到 {path}（{len(state_dict) // 2} 层）")


def load_lora(model: nn.Module, path, strict: bool = True) -> int:
    """从 {path}/adapter.pt 加载 A/B 权重，覆盖模型中对应的 LoRALinear。

    要求模型已经过 apply_lora()（结构必须先存在，本函数只灌权重）。
    strict=True 时，任何一个 LoRA 层在文件里找不到对应权重都会报错。
    返回成功加载的层数。
    """
    path = Path(path)
    weight_file = path / "adapter.pt"
    if not weight_file.exists():
        raise FileNotFoundError(f"[LoRA] 找不到 adapter 权重文件：{weight_file}\n"
                                f"请先运行 SFT/DPO 训练生成 adapter。")

    state_dict = torch.load(weight_file, map_location="cpu")
    loaded = 0
    missing = []
    for name, m in iter_lora_modules(model):
        key_a = f"{name}.lora_A.weight"
        key_b = f"{name}.lora_B.weight"
        if key_a in state_dict and key_b in state_dict:
            m.lora_A.data.copy_(state_dict[key_a].to(dtype=m.lora_A.dtype, device=m.lora_A.device))
            m.lora_B.data.copy_(state_dict[key_b].to(dtype=m.lora_B.dtype, device=m.lora_B.device))
            loaded += 1
        else:
            missing.append(name)

    if missing and strict:
        raise RuntimeError(f"[LoRA] adapter 文件缺少 {len(missing)} 层的权重，"
                           f"例如：{missing[:3]}。请确认 adapter 与当前 apply_lora 配置一致。")
    if loaded == 0:
        raise RuntimeError(f"[LoRA] 没有加载到任何权重，请检查 {weight_file} 内容。")

    # 校验 rank 是否一致（不一致通常意味着训练与推理的 lora 配置不同）。
    config_file = path / "adapter_config.json"
    if config_file.exists():
        with open(config_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
        for _, m in iter_lora_modules(model):
            if meta.get("r") != m.r:
                print(f"[LoRA] 警告：adapter 的 r={meta.get('r')} 与当前模型的 r={m.r} 不一致，"
                      f"权重形状可能不匹配（若刚才 copy 没报错则形状恰好一致，可忽略）。")
            break

    print(f"[LoRA] 已从 {path} 加载 {loaded} 层 adapter 权重")
    return loaded


def merge_lora(model: nn.Module) -> int:
    """（可选）把 LoRA 旁路合并回基座权重：W += scaling * B @ A。

    合并后即使 enabled=False，效果也等同于合并前的 enabled=True。
    主要用于导出部署；本项目按干员切换 adapter，因此一般不需要合并。
    返回合并的层数。
    """
    count = 0
    for _, m in iter_lora_modules(model):
        # B (out, r) @ A (r, in) -> (out, in)，与 W 同形状。
        delta = (m.lora_B @ m.lora_A) * m.scaling
        m.linear.weight.data += delta.to(dtype=m.linear.weight.dtype)
        # 合并后清空旁路并关闭，避免重复生效。
        nn.init.zeros_(m.lora_A)
        nn.init.zeros_(m.lora_B)
        m.enabled = False
        count += 1
    return count


if __name__ == "__main__":
    # ======================== 自测（不依赖 transformers） ========================
    # 用一个手工搭的小模型验证 apply / forward / disable / save / load / reset。
    import tempfile

    class TinyAttention(nn.Module):
        def __init__(self, dim=16):
            super().__init__()
            self.q_proj = nn.Linear(dim, dim)
            self.k_proj = nn.Linear(dim, dim)   # 不在 target 里，不应被替换
            self.v_proj = nn.Linear(dim, dim)

        def forward(self, x):
            return self.q_proj(x) + self.k_proj(x) + self.v_proj(x)

    class TinyModel(nn.Module):
        def __init__(self, dim=16):
            super().__init__()
            self.layers = nn.ModuleList([TinyAttention(dim) for _ in range(2)])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    torch.manual_seed(0)
    model = TinyModel()
    x = torch.randn(3, 16)

    # 0) 记录注入 LoRA 之前的原始输出，作为基准
    with torch.no_grad():
        out_plain = model(x)

    # 1) apply_lora：2 层 × (q_proj + v_proj) = 4 个替换
    n = apply_lora(model, target_modules=("q_proj", "v_proj"), r=4, alpha=8.0)
    assert n == 4, f"期望替换 4 层，实际 {n}"
    assert isinstance(model.layers[0].q_proj, LoRALinear)
    assert not isinstance(model.layers[0].k_proj, LoRALinear)

    # 2) 初始时 B=0，输出应与未注入前一致
    with torch.no_grad():
        out_with_lora = model(x)
    assert torch.allclose(out_with_lora, out_plain, atol=1e-5), "B=0 时输出应与原模型一致"

    # 3) 手动改动 B，旁路应生效；disable_lora 内应恢复原输出
    with torch.no_grad():
        for _, m in iter_lora_modules(model):
            m.lora_B.fill_(0.5)
        out_delta = model(x)
        with disable_lora(model):
            out_disabled = model(x)
    assert not torch.allclose(out_delta, out_plain), "B 非零后输出应改变"
    assert torch.allclose(out_disabled, out_plain, atol=1e-5), "disable 后应回到原模型输出"

    # 4) save / load：存出后再改乱权重，加载后应恢复
    with tempfile.TemporaryDirectory() as tmp:
        save_lora(model, tmp)
        with torch.no_grad():
            for _, m in iter_lora_modules(model):
                m.lora_B.fill_(9.9)
        loaded = load_lora(model, tmp)
        assert loaded == 4
        with torch.no_grad():
            for _, m in iter_lora_modules(model):
                assert torch.allclose(m.lora_B, torch.full_like(m.lora_B, 0.5))

    # 5) reset：B 应回到 0
    reset_lora_parameters(model)
    for _, m in iter_lora_modules(model):
        assert torch.count_nonzero(m.lora_B) == 0

    print("[自测] lora.py 全部断言通过。")
