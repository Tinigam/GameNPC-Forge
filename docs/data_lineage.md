# 数据血缘（Data Lineage）

本项目全部数据可从源头脚本重新生成（这也是 `data/processed/`、`data/memories/` 等
目录被 `.gitignore` 排除的原因——它们是产物，不是资产）。本文档记录三条链路
（语音主线 / 剧情记忆线 / 评测线）每一环的输入、输出、脚本、关键过滤规则与重跑方法，
规则描述均摘自各脚本头部注释，改动脚本后请同步本文档。

总览：

```
PRTS Wiki ──prts_crawler──> data/raw/operators/{干员}.json
      ──operator_parser──> {干员}_parsed.json
      ──build_dataset──> data/processed/by_operator/*.jsonl
      ──sft_trainer / dpo_trainer──> checkpoints/

ark-text-extractor 输出 ──story_dialogue_extractor──> data/story_dialogues/
      ──memory_builder──> data/memories/ ──build_indices(memory_store)──> data/memory_indices/

questions_v1(冻结) + questions_v2 ──make_blind_round──> blind_rounds_rN.json ──> ai_blind_judge_rN.md
```

---

## 一、语音主线（训练数据）

### 1. PRTS Wiki 爬取 → `data/raw/operators/{干员名}.json`

- **脚本**：`src/crawler/prts_crawler.py`（模块 8）
- **输入**：https://prts.wiki （阿米娅 / 凯尔希 / 银灰 / W / 能天使 共 5 位）
- **输出**：`data/raw/operators/{干员名}.json`（原始档案 + 语音台词，不入库）
- **关键规则**：
  - 优先走 MediaWiki API 取 wikitext 源码再用正则提取语音表格，结构稳定；
    失败时降级用 BeautifulSoup 解析渲染页面；
  - 爬取纪律：请求间隔 ≥1 秒，超时/5xx 重试 3 次，404 只记录跳过，
    全部请求带注明学习用途的 User-Agent。
- **重跑**：`python -m src.crawler.prts_crawler`（全量 5 位干员）

### 2. 解析清洗 → `data/raw/operators/{干员名}_parsed.json`

- **脚本**：`src/crawler/operator_parser.py`（模块 9）
- **输入**：上一步的 `{干员名}.json`
- **输出**：`{干员名}_parsed.json`（name/codename/persona/mood/profession/
  faction/voice_lines/catchphrases/topics 等）
- **关键规则**：
  - `extract_persona`：profile + personality + profession + faction 综合成
    100-200 字 persona，供 system prompt 使用；
  - `categorize_voice_lines`：≥10 字进主 `voice_lines`；<10 字短台词不丢弃，
    分流进 `catchphrases`（口头禅/性格标记）；剥离解锁标注残留，
    `FUNCTIONAL_BLACKLIST` 兜底过滤纯功能性长句；
  - `generate_topics`：提取 5-8 个常聊话题关键词。
- **重跑**：`python -m src.crawler.operator_parser`

### 3. 数据集构造 → `data/processed/by_operator/*.jsonl`

- **脚本**：`data/build_dataset.py`（模块 10，Phase 4/5 重构版）
- **输入**：`*_parsed.json`、`data/story_dialogues/`（剧情样本）、
  `data/personas/{key}_persona_enhanced.json`（system 模板，缺失回退
  `build_system_prompt`）、`data/general/general_chat.jsonl`（通用指令数据，
  不可用回退内置 40 条）
- **输出**：`data/processed/` 下全体合并的 `sft_train/val.jsonl`、
  `dpo_train/val.jsonl`，以及 `by_operator/` 按干员拆分版（训练器实际消费）
- **关键规则**：
  - 两种模式：`--mode base`（Phase 0-3 原始模板扩增逻辑，对照实验用）与
    `--mode enhanced`（默认，剧情真实对话混入，淘汰有"话题↔台词"错配的
    TOPIC_TEMPLATES 扩增）；
  - enhanced SFT 构成：剧情样本 ~50%（response=剧情真实台词 5-60 字，
    每个 source_file 最多 4 条）+ 语音台词情境 ~35% + 口头禅 ~10% + 自我介绍 ~5%；
  - DPO：三策略（平淡改写/极简/性格相反）~75% + 跨角色对比负样本 ~25%；
  - 9.2 增强：通用指令混入、多轮样本（可选 `history` 字段）、知识边界
    负样本进 DPO + 否认正样本进 SFT；
  - Phase 5：记忆利用样本进 SFT（system 带【你的记忆】注入块，与推理端
    逐字一致），边界陷阱/情绪共情/lore 事实只进 DPO；
  - `random.seed(42)` 保证可复现。
- **重跑**：`python data/build_dataset.py`（或 `--mode base`）

### 4. 训练 → `checkpoints/`

- **脚本**：`src/sft_trainer.py`（模块 4，手写 LoRA 训练循环，不用 HF Trainer/peft）、
  `src/dpo_trainer.py`（模块 5，手写 DPO，不用 TRL）
- **输入**：`configs/sft*.yaml` / `configs/dpo*.yaml` +
  `by_operator/sft_{key}_train/val.jsonl`（DPO 同理）
- **输出**：`checkpoints/lora/{key}/` 各干员 LoRA adapter（不入库，可复现）
- **关键规则**：
  - SFT：基座只加载一次，逐干员 `reset_lora_parameters()` 重置 A/B 等价于
    换 adapter；AdamW 只优化 LoRA 参数，warmup/cosine 调度，逐 epoch 算 val loss；
  - DPO：参考模型零显存技巧——同一模型上 `disable_lora()` 上下文关掉 LoRA
    旁路做参考前向（π_ref = SFT 后的基座行为）。
- **重跑**：
  - `python src/sft_trainer.py --config configs/sft_4b_8bit.yaml [--operator amiya]`
  - `python src/dpo_trainer.py --config configs/dpo_4b_8bit.yaml [--operator amiya]`
- **追溯**：训练前后用 `tools/experiment_manifest.py record` 记录
  配置/数据哈希与 git commit 到 `docs/experiments/manifest.jsonl`。

---

## 二、剧情记忆线

### 1. 剧情对话提取 → `data/story_dialogues/{干员}.jsonl`

- **脚本**：`src/crawler/story_dialogue_extractor.py`（模块 11）
- **输入**：`ark-text-extractor/output/all/`（ArknightsGameData 剧情文本的
  结构化结果，3600+ 个 .jsonl，外部工具，不入库）+ `data/operator_aliases.json`
  （canonical_name → speaker 别名表）
- **输出**：`data/story_dialogues/{canonical_name}.jsonl`，每行含
  source_file/category/speaker_original/form/text/context_before/context_after
- **关键规则**：
  - 只用 `event.kind == dialogue`（narration 仅作上下文）；
  - speaker 按别名表精确匹配，异格/化名（如 W 的"维什戴尔"）归入
    canonical_name，`form` 记录实际匹配到的原始 speaker；
  - `context_before` 取同文件前 3 条、`context_after` 后 1 条；
  - category 映射：main→主线 / activities→活动 / memory→密录，其余原样。
- **重跑**：`python -m src.crawler.story_dialogue_extractor`
  （argparse 默认值即约定路径，直接可跑）

### 2. 记忆卡片构造 → `data/memories/{key}_memories.json`

- **脚本**：`src/memory/memory_builder.py`（模块 12，规则骨架，不依赖 LLM）
- **输入**：`data/story_dialogues/{干员}.jsonl` +
  `data/raw/operators/{中文名}.json`（canonical→codename 映射）
- **输出**：`data/memories/{key}_memories.json`
  （key = codename 小写：amiya/kaltsit/silverash/w/exusiai）
- **关键规则**：
  - 按 source_file 分组，只保留 category ∈ {主线, 活动, 密录}，噪音类别丢弃；
  - 组打分 = 台词数×2 + 台词情感命中×3 + 上下文情感命中×1（情感词表见
    `EMOTION_KEYWORDS`），取 top N（阿米娅/凯尔希/W N=12，银灰/能天使 N=8）；
  - 产物是**人工润色草稿**：memory_summary 为规则模板拼的第一人称骨架，
    每张卡片带 `draft: true`，`impact_on_character` 留空待人工填写。
- **重跑**：`python -m src.memory.memory_builder`

### 3. 记忆索引 → `data/memory_indices/`

- **脚本**：`src/memory/build_indices.py`（模块 13 配套 CLI），核心逻辑在
  `src/memory/memory_store.py`（MemoryStore）
- **输入**：`data/memories/{key}_memories.json`（兼容顶层列表或 dict 包裹）
- **输出**：`data/memory_indices/{key}.npy`（向量矩阵）+ `{key}_meta.json`（卡片列表）
- **关键规则**：BAAI/bge-small-zh-v1.5 编码，向量 L2 归一化后 numpy 暴力点积
  = cosine 相似度（每干员 5-15 条，规模太小不上 FAISS）；加载索引检索时
  不需要重新加载 embedder。
- **重跑**：`python -m src.memory.build_indices [--operator amiya]`

---

## 三、评测线（AI 盲判）

### 1. 题集 → `tools/questions_v1.py` / `tools/questions_v2.py`

- **v1（老 25 题）**：**已冻结**（2026-08-12 起禁止任何修改，否则 r1-r18
  历史轮次失去可比性）。5 干员 × 5 题（风格 2/记忆 2/边界 1），
  `use_memory=True` 的题生成时开启记忆检索。
- **v2（新 25 题）**：阶段二扩容，每干员 5 类各 1（多轮上下文/记忆命中/
  出戏诱导/长情境审题/边界陷阱），多轮题带可选 `history` 字段。
- 新题须过泄漏检查：`./.venv/Scripts/python tools/check_leakage.py`
  （与训练语料最长公共子串 ≤12 字为正常）。

### 2. 出题 → `docs/experiments/blind_rounds_r{N}.json`

- **脚本**：`tools/make_blind_round.py`
- **输入**：题集（`--q v1/v2/all`）+ 当前微调 checkpoint + 历史轮次存档
  （基座答案复用：基座模型不变，答过的题永不重跑）
- **输出**：`docs/experiments/blind_rounds_r{N}.json`，元素含
  round/operator/question/A/B/swap，`--samples 3` 时附 `tuned_samples`
  （A/B 仍放第 1 条，向后兼容）
- **关键规则**：微调答案用当前 checkpoint 生成后重新乱序（swap 记录
  A/B 哪侧是基座）；不改动历史轮次文件（r1 起已在网站挂出）。
- **重跑**：`.venv/Scripts/python tools/make_blind_round.py 19 --q all --samples 3 --4b8bit`

### 3. 判词 → `docs/experiments/ai_blind_judge_r{N}.md`

- 人工/AI 对盲测轮次逐题判词（不知道 A/B 哪侧是微调），k 采样轮次按
  3 条多数表现定干净/脏；
- 辅助工具：`./.venv/Scripts/python tools/scan_blind_round.py {N}`
  对已知失败模式（元叙述出戏/自称错乱/错称博士）做正则初筛，只标嫌疑，
  以判词为准；
- 判词结论沉淀回数据侧（Phase 5 的四类修复样本即 r18 判词驱动）。

---

## 校验入口

- 结构/类型契约：`./.venv/Scripts/python tools/validate_schema.py`
  （四类数据：训练 jsonl / 记忆卡片 / _parsed.json / 盲测轮次）
- 训练集内容正确性：`python data/validate_dataset.py`
  （元叙述泄漏、chosen==rejected 等）
- 题集泄漏：`./.venv/Scripts/python tools/check_leakage.py`
