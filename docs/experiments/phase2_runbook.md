# 阶段二执行手册（防上下文丢失）

> 本文件是当前训练-评测管线的完整操作序列，覆盖 W2 收尾 → r20 消融判词
> → W4 主训练 → r21 起达标循环。每一步附确切命令与前置检查。

## 纪律与红线

- **Git**：commit/push 只在用户当场明确说"push"时执行。
- **Python**：一律 `./.venv/Scripts/python`；脚本前加 `PYTHONIOENCODING=utf-8`。
- **文风**：禁用 实锤/碾压/翻车/病灶/天花板/高光/帮凶/惊艳/炸裂/神器/起飞。
  rubric v2 正式术语可用：重复爆炸/干净/脏题/硬伤/前提沦陷/人物错置/答非所问/平庸。
- **判分口径**：`docs/eval_rubric.md` v2。干净 = k=3 采样多数决（≥2/3 干净）。
- 判词存档命名 `docs/experiments/ai_blind_judge_rN.md`。

## ① W2 收尾（后台 bash-e0m185rz 完成通知到达后）

```bash
# 确认 DPO 真跑完（两个 dpo_train_state.pt 都存在）
ls checkpoints/lora_w2_ep6/{amiya,exusiai}/
# 拷入评测目录（已有 r18 的 kaltsit/silverash/w）
cp -r checkpoints/lora_w2_ep6/amiya checkpoints/lora_w2_ep6/exusiai checkpoints/lora_w2_eval/
```

## ② r20 出题（消融专用 20 题，约 25-35 分钟）

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python tools/make_blind_round.py 20 \
  --q all --samples 3 --ckpt checkpoints/lora_w2_eval --ops 阿米娅,能天使 \
  > logs/blind_r20.log 2>&1
```

- 产出 `docs/experiments/blind_rounds_r20.json`，题号为原 50 题集编号
  （阿米娅 1,2,3,9,10,26,27,28,29,30；能天使 7,8,23,24,25,46,47,48,49,50）。
- 基座答案自动复用 r19 存档。

## ③ r20 判词（AI 评委，与 r19 同题配对）

- r19 判词对照：`docs/experiments/ai_blind_judge_r19.md` 逐题表（行 19-68）。
- 只判上述 20 题；判定规则：**干净数与 r19 同题相比无显著恶化
  → W4 用提速六件套（现 configs/sft_4b_8bit.yaml / dpo_4b_8bit.yaml 即是）；
  显著恶化 → 改回 epochs 10/5、max_len 512/512、batch 2/1、grad_accum 8/16**。
- 存档 `docs/experiments/ai_blind_judge_r20.md`，注明消融结论。
- 注意：纠错器词典补收（炎-龙门/onaut/特蕾缪安）**有意推迟到本消融之后**，
  判 r20 时不要加。

## ④ W4 主训练（全员，约 8-15 小时）

```bash
# 关键前置：整体移走 r18 权重（续训签名相同会静默跳过！）
mv checkpoints/lora_4b_8bit checkpoints/lora_4b_8bit_r18_backup
# 链式后台跑（若结论是回退超参，先改两个 configs 再启动）
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python src/sft_trainer.py \
  --config configs/sft_4b_8bit.yaml > logs/w4_sft.log 2>&1 && \
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python src/dpo_trainer.py \
  --config configs/dpo_4b_8bit.yaml > logs/w4_dpo.log 2>&1
```

- 数据：`data/processed/`（W3/W3b 新数据 + 03:55 起两次重生成：
  system prompt 逐字对齐评测 blended、活动代号全部自然化为《中文名》，
  见 `diagnosis_system_prompt_mismatch.md`）。**不要**用
  `data/processed_r18/`（那是 W2 消融专用旧数据复刻）。
- 支持断点续训（同签名存档自动续）；stdout 块缓冲，用文件时间戳 + nvidia-smi 判活。
- 若 W4 行为异常，先怀疑 W3/W3b 数据生成逻辑（子代理实现，未逐行 review）。
- W4 完成后、r21 出题前：执行 `python tools/naturalize_memory_cards.py` +
  `python -m src.memory.build_indices`（推理端记忆卡片事件名自然化 + 重建索引；
  刻意推迟至此是为了不给 W2/r20 消融引入对照外变量）。

## ⑤ r21 起达标循环

1. `make_blind_round.py 21 --q all --samples 3 --4b8bit`（全 50 题，无 --ops）
2. AI 判词 → `ai_blind_judge_r21.md`，与 r19 基线（22/50）对比
3. 诊断 → 优化（数据/纠错器词典，此时可补收炎-龙门/onaut/特蕾缪安）→ 再训
4. 达标 = 连续两轮干净 ≥46/50；连续 5 轮无实质提升 → 停滞归因报告 + 残留问题清单

## 已完成备查

- W2 消融保护：`docs/experiments/w2_ablation_guard.md`
  （DPO 配置已切 `data/processed_r18`；能天使 SFT 用旧数据系时间线推断）
- W3：`docs/experiments/w3_data_governance.md`；W3b：`docs/experiments/w3b_memory_affirm.md`
- r19 基线：干净 22/50，微调:基座:平=30:13:7，分干员 7/3/6/3/3（阿米娅/凯尔希/银灰/W/能天使）
