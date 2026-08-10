# GameNPC-Forge 项目规划

基于 PyTorch 手写 LoRA + DPO 的明日方舟干员 AI 对话系统。
本文档记录架构原则、阶段历史、模块总表、数据策略与训练基线。
修订：2026-08-09 基础版与两条增量路线（人格分析、记忆系统）完成；
2026-08-10 基座切换 Qwen3-1.7B，4B QLoRA 支线就绪。

---

## 一、项目定位与架构原则

### 1.1 目标

- 不依赖 HuggingFace Trainer / TRL / peft，手写 LoRA 与 DPO 训练循环（教学目的）
- 5 个干员（阿米娅、凯尔希、银灰、W、能天使）各有独立 LoRA adapter
- 终端 Demo：干员可主动发消息，用户 `@干员名` 聊天，多轮上下文
- 增量目标：回复有深度人格层次（剧情建模），能"回忆"剧情真实经历（记忆检索）

### 1.2 核心架构（三条通道，各管一件事）

| 通道 | 管什么 | 实现 | 载体 |
|------|--------|------|------|
| 风格 | 怎么说话（语气、口癖） | LoRA 训练进参数 | SFT/DPO adapter |
| 人格 | 是谁（性格、关系、成长） | 剧情分析生成 persona | system prompt |
| 知识 | 经历过什么（剧情事实） | 推理时检索注入，不训练 | system prompt 动态段 |

小模型参数容量小，只让它记"风格"；人格写成 prompt 让它读；知识摆在
prompt 里让它抄。训练成本与知识更新解耦。

### 1.3 硬件与技术约束

- 单卡 RTX 4070 Laptop 8GB；当前基座 Qwen/Qwen3-1.7B（bf16，约 3.4GB）
- LoRA r=8 注入 q/v_proj，可训练参数 <0.1%；训练峰值约 7.9GB
- 4B 支线：Qwen3-4B-Instruct-2507 + bitsandbytes nf4 量化（加载约 2.7GB）
- Python 3.13 venv：torch 2.6.0+cu124、transformers 5.14.1
- 全部 `.py` 脚本 + 中文注释，每个文件带 `__main__` 自测；文件读写显式 utf-8
- Qwen3 混合思考模型：所有 `apply_chat_template` 调用统一 `enable_thinking=False`

---

## 二、阶段历史

### Phase 0：基础版（完成）

PRTS 语音台词爬取 → 清洗 → 模板构数据 → SFT/DPO → Demo。
结论：10 epoch / lr 2e-4 / DPO 5 epoch 为平衡点（3 轮欠训练，20 轮过拟合拼碎片）；
模板扩增存在"话题↔台词"错配，后由 Phase 4 的数据重构解决。

### Phase 1：剧情数据基建（完成）

ark-text-extractor 接入，sparse checkout 仅 98MB。提取 3668 脚本 / 438292 事件。
干员对话量：阿米娅 6290、凯尔希 5461、W 2061（含维什戴尔 137）、银灰 1697、
能天使 1234。关键发现：霜星之死情感核心在主线 6-14 而非 6-16。

### Phase 2：剧情记忆系统（完成）

记忆卡片：阿米娅/凯尔希/W 各 12 张、银灰/能天使各 8 张，规则骨架+人工润色。
bge 检索阈值实测 0.5→0.4。注入指令用硬指令（小模型对软指令不敏感）。
`@阿米娅 你还记得霜星吗` 记忆开/关对照差异显著。

### Phase 3：人格分析增强（完成）

规则统计全部真实计算（凯尔希平均句长 18.1 字 vs 阿米娅 12.5 字，与设定吻合）。
阿米娅各形态在剧情中无独立 speaker 台词，`--form` 仅 W（维什戴尔）等少数可用。

### Phase 4：训练数据重构与重训（完成）

enhanced 数据：剧情真实配对 + 语音台词 + 通用指令 15% + 多轮样本 + 边界否认
（10 种问法）。结论：数据侧改进在 0.5B 上收益饱和，遂升级 1.5B。

### Phase 5：1.5B 时代迭代收敛（完成，2026-08-09 至 08-10）

自动评测 65/100 峰值，AI 盲判峰值 20:3:2（r5），干净题数峰值 18/25，
之后 9 轮在 13-18 震荡。瓶颈分析（docs/experiments/bottleneck_analysis.md）：
可工程化的系统错误（元叙述/AI 腔/英文泄漏/注入格式泄漏）已清零，
剩余错误为基座权重级（顺前提编造、发散）。决定换基座。

### Phase 6：基座切换 Qwen3-1.7B（完成，2026-08-10）

全链 SFT(10ep)→DPO(5ep)→评测一次通过。r12 盲判（基座答案全部重生成）：
盲判 19:4:2、干净 16/25、自动 64——与 1.5B 峰值平手，未带来质变。
变化：微调侧重复失控清零（转移到基座侧）；两道边界题首次干净否认；
微调侧偶发人名/性别 lore 小错。
结论：瓶颈不在 1.5B→1.7B 量级差，转向 4B QLoRA 与数据扩容两条路。

### Phase 7（下一步，待决策）

- 4B QLoRA 全链：环境已就绪（bitsandbytes Windows 可用、nf4 加载 2.7GB、
  LoRA 注入 72 层验证通过，探测记录 docs/experiments/qlora_4b_probe.md），
  配置 configs/sft_4b.yaml / dpo_4b.yaml，产物隔离在 checkpoints/lora_4b/
- 或：训练数据扩容（剧情对话增强 SFT 到 2000+ 条）后在 1.7B 上复测

---

## 三、模块总表

| # | 文件 | 职责 | 阶段 |
|---|------|------|------|
| 1 | `src/lora.py` | 手写 LoRALinear/注入/disable/存取/merge（兼容 4-bit 层） | 0 |
| 2 | `src/model_utils.py` | 模型/tokenizer 加载（含 4-bit 路径）、冻结 | 0 |
| 3 | `src/data.py` | SFT/DPO Dataset 与 collator（prompt 段 labels=-100） | 0 |
| 4 | `src/sft_trainer.py` | 手写 SFT 循环（梯度累积/cosine/OOM 保护） | 0 |
| 5 | `src/dpo_trainer.py` | 手写 DPO loss + reward_margin（参考模型=disable_lora 同模型前向） | 0 |
| 6 | `src/inference.py` | NPCManager：单基座热切换 adapter、多轮 history、生成体检重试 | 0，Phase 2/3 扩展 |
| 7 | `src/terminal_chat.py` | 终端 Demo（@路由/random/list/clear/quit） | 0，Phase 2/3 扩展 |
| 8 | `src/crawler/prts_crawler.py` | PRTS 爬取（API 优先/BS4 降级，1s 节流，3 次重试） | 0 |
| 9 | `src/crawler/operator_parser.py` | 清洗、persona 拼接、topics、catchphrases 分流 | 0 |
| 10 | `data/build_dataset.py` | SFT/DPO 数据构造（enhanced 模式，seed=42） | 0，Phase 4 重构 |
| 11 | `src/crawler/story_dialogue_extractor.py` | 剧情对话提取 | 1 |
| 12 | `src/memory/memory_builder.py` | 记忆卡片（规则骨架+人工润色） | 2 |
| 13 | `src/memory/memory_store.py` | bge 嵌入 + numpy 检索 | 2 |
| 14 | `src/memory/memory_injector.py` | 记忆格式化注入 | 2 |
| 15 | `src/personality/personality_analyzer.py` | 人格分析（规则骨架） | 3 |
| 16 | `src/personality/persona_manager.py` | base/enhanced/blended persona 管理、形态切换、关系事实注入 | 3 |

目录契约：`checkpoints/lora/{key}/`、`data/processed/by_operator/{sft,dpo}_{key}_{train,val}.jsonl`、
operator_key ∈ {amiya, kaltsit, silverash, w, exusiai}。

---

## 四、数据策略

### 4.1 异格合并（保守原则）

- 映射表 `data/operator_aliases.json`：只放确认同一人的不同形态
  （W/维什戴尔、阿米娅各形态、银灰/恩希欧迪斯）
- 禁止条目：`凯尔希（Mon3tr）`——Mon3tr 是召唤物，非形态，已剔除
- 别名归并到 canonical_name，保留原始形态名 `form` 字段；密录对话标记
  `context: personal_record`

### 4.2 数据分层优先级（Phase 4 生效）

1. 剧情真实配对（情境→台词，语义天然匹配）
2. 语音台词情境配对（按 title 生成情境）
3. 模板扩增（仅口头禅等少量补充；"话题×模板"扩增因错配问题淘汰）

### 4.3 关键格式契约

- SFT 行：`{"system","prompt","response"}`，可选 `history`；DPO 行：
  `{"system","prompt","chosen","rejected"}`
- parsed json：`voice_lines` + `catchphrases`（<10 字口头禅不丢弃，配情境样本）
- 记忆卡片：`event_id/event_name/memory_summary(第一人称,≤100字)/emotional_tags/
  related_people/key_quotes/impact_on_character/emotional_intensity`
- 编码文本：`{event_name}。{memory_summary}。相关人物：{related_people}`

---

## 五、设计约束与风险对策

**数据获取**
- PRTS：API wikitext 优先、BS4 降级；≥1s 节流、3 次重试、404 跳过
- 剧情仓库：sparse checkout；说话人含"？？？"/昵称，接受召回不全

**小模型能力上限（反复验证过的教训）**
- 不让小模型做精细结构化输出（big_five、JSON 打分）——规则骨架+人工编辑兜底
- 不让小模型背知识——检索注入替代
- 生成参数 temperature 0.6（0.7 易发散）；过拟合即拼碎片，epoch 以 val_loss 与抽检为准

**训练策略**
- DPO 参考模型 = `disable_lora` 同模型前向，零额外显存
- 数据修复后一律从零重训，不做增量续训
- B 零初始化保证起点恒等

**版权合规**
- 语音台词/剧情文本版权归原作者（鹰角网络）及 PRTS 社区，仅个人学习用途
- raw 剧情文件、ArknightsGameData、extractor 输出不进 git
- README 必含数据来源声明

---

## 六、训练配置基线

| 项 | 值 | 依据 |
|----|----|----|
| 基座 | Qwen/Qwen3-1.7B（bf16） | Phase 6；0.5B/1.5B 均已触顶 |
| SFT epochs / lr | 10 / 2e-4 | 3 轮欠训练、20 轮过拟合，10 轮平衡点 |
| DPO epochs / lr / beta | 5 / 5e-5 / 0.1 | reward_margin 显著上升即达标 |
| LoRA | r=8, alpha=16, dropout=0.05, q/v_proj | <0.1% 参数 |
| 推理 | temp 0.6, top_p 0.9, rep_penalty 1.1, max_new 200 | 0.7 发散跑题；低温 0.35 风格变平无增益 |
| 4B 支线 | nf4 + double quant，batch 减半累积翻倍 | 加载 2.7GB，bf16 必 OOM |

---

## 七、数据来源声明

本项目使用的干员语音台词、档案资料来源于 [PRTS Wiki](https://prts.wiki)，
剧情文本来源于游戏公开数据（经 [ark-text-extractor](https://github.com/etnAtker/ark-text-extractor)
自 [ArknightsGameData](https://github.com/Kengxxiao/ArknightsGameData) 解析），
仅供个人学习研究使用。

- 数据版权归原作者（鹰角网络）及相关社区所有
- 本项目仅用于个人学习和技术研究，不做商业用途
- 原始剧情文件不包含在仓库内，使用者需自行按上述来源获取
