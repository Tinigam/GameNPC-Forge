# 4B QLoRA 环境探测留档（2026-08-10）

## 结论：可行，环境已就绪，等 1.7B 验证结果决定是否切换

| 项目 | 结果 |
|------|------|
| bitsandbytes | 0.50.0，Windows 原生 wheel，安装即用 |
| 4-bit nf4 加载 Qwen3-4B-Instruct-2507 | 成功，CUDA |
| 加载显存 | **2.68GB**（bf16 需 ~8GB，会 OOM） |
| 生成峰值显存 | 2.72GB |
| LoRA 注入（q_proj/v_proj） | 72 层成功 |

## 环境适配记录

1. **HF 缓存软链权限（WinError 1314）**：Windows 无开发者模式时 `snapshot_download`
   建软链失败。解法：环境变量 `HF_HUB_DISABLE_SYMLINKS=1`（huggingface_hub 1.27 支持）。
2. **4-bit 层 weight 是 uint8**：`LoRALinear` 原来直接用 `linear.weight.dtype` 建 A/B，
   在 Linear4bit 上会得到 uint8 矩阵，matmul 会报错。已修：dtype 非 fp16/bf16/fp32 时
   显式用 bf16（`src/lora.py`）。
3. **量化模型不能再 `.to(device)`**：device_map 已上卡，`.to()` 会触发权重复制。
   `load_base_model` 里已按 load_in_4bit 分支跳过。
4. **2507 是非思考模型**：chat template 不传 enable_thinking 也无 think 段；
   代码里统一传 `enable_thinking=False`，该模板静默忽略此变量，无害。

## 训练配置

- `configs/sft_4b.yaml` / `configs/dpo_4b.yaml`：batch 减半累积翻倍（等效 batch 不变），
  产物输出到 `checkpoints/lora_4b/`（与 1.7B 的 `checkpoints/lora/` 隔离）。
- DPO 参考模型走 disable_lora 同模型方案，无双份驻留，4-bit 下显存充裕。

## 待办

- [ ] 跑通 `configs/sft_4b.yaml` 单干员 1 epoch 训练冒烟（验证 4-bit 反向传播 + LoRA 保存/加载）
- [ ] 1.7B r12 盲判结论出来后，由用户决定是否切换 4B 全链
