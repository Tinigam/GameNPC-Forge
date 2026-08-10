# 修复轮 3 数据改动说明（2026-08-10）

针对 r3 盲判（ai_blind_judge_r3.md，微调 18:4:3、干净 14/25）暴露的问题做的数据手术，全部由 agent-3 实施，仅增量修改 `data/build_dataset.py`。

## 问题 → 对策

| r3 病灶 | 对策 |
|---------|------|
| 边界题顺前提默认（Q19/22/25） | SFT 新增 `_boundary_sft_fix3`：每干员 12 条边界否认正样本，三要素=角色口吻显式否认+点出正主+转移真实话题（此前边界只在 DPO，行为没进 SFT 主轴） |
| AI 腔免责（Q14「作为一个人工智能」） | DPO `_ai_disclaimer_pairs`：每干员 4 对，rejected=AI 免责声明 |
| 英文出戏（Q11） | DPO `_english_reply_pairs`：每干员 4 对，rejected=整句英文 |
| 幻觉人名（Q15「斯科特」Q16「博尔特」） | DPO `_fake_name_pairs`：每干员 4 对，rejected 把「博士/老板」换成编造名 |
| 阿米娅身份错乱残留（Q10「阿米娅博士」） | DPO `_identity_extra_pairs_fix3`：阿米娅追加 4 对自称负样本（上轮 50 对保留） |
| lore 张冠李戴（霜星=干员、维什戴尔=自取） | SFT `_lore_sft_fix3`：阿米娅×特蕾西娅/霜星、W×维什戴尔（14-20「这个名字是她给我的」）等正样本，事实均核对 data/memories/ 卡片原文 |
| （附带）记忆模板「并肩的日子」对敌方人物不成立 | 改为「相遇的经历」 |

## 数据量（轮2 → 轮3）

- sft_train 902 → **960**（+58）；sft_val 225 → 240
- dpo_train 575 → **626**（+51）；dpo_val 144 → 157

## 验证

- `validate_dataset.py` 4 文件全通过
- 元叙述正则扫描：sft response 0 命中 / dpo chosen 0 命中
- 父 agent 抽查：凯尔希边界否认（点出正主能天使+转移医疗部）、能天使边界否认（点出银灰+转移快递苹果派）、英文 rejected 对，均合格

## 刻意未动（单变量原则）

- memory_injector 注入块仍含「主线 X-X」字样：r3 元叙述已清零，继续保留观察
- 自动评测 rubric 未修：r3 已判定其系统性低估角色化回复，但不移动终点线，仍以原口径跑分

训练链：`tools/run_fix3_chain.sh`（Start-Process 分离进程），日志 `docs/experiments/logs/fix3_chain.log`，产出 `results_fix3.json`。checkpoints 备份：`lora_fix2_backup`（轮 2 模型）。
