# GameNPC-Forge · 明日方舟干员 AI 对话系统

基于 PyTorch LoRA + DPO 的《明日方舟》干员角色扮演对话系统。
以 Qwen3-4B-Instruct-2507 + 8-bit QLoRA 为当前主线（Qwen3-1.7B bf16 为历史基线，
两者产物与配置完全隔离），为阿米娅、凯尔希、银灰、W、能天使五位干员
各训练一个独立的 LoRA adapter，并通过终端 Demo 实现多角色切换对话与干员主动消息。

不依赖 HuggingFace Trainer / TRL / peft，LoRA 注入、SFT 训练循环、
DPO loss、参考模型零显存技巧全部自行实现，transformers 仅用于
`AutoModelForCausalLM` / `AutoTokenizer`。

系统按三个通道拆分（小模型容量有限，三个问题分开解）：

- 风格进参数：LoRA + DPO 训练，让模型学会角色的说话风格；
- 人格进 system prompt：对全部剧情台词做规则统计，生成人格分析报告，
  由 PersonaManager 组装进 system prompt；
- 知识进 prompt 动态段：剧情记忆卡片用 bge 向量检索，命中后当轮注入
  system prompt——检索注入而非训练，训练成本与知识更新解耦。

> 模型卡（能力边界/训练数据/评测协议/风险说明）见 `MODEL_CARD.md`；
> 阶段一实验结论与阶段二计划见下文「实验记录」。

## 目录结构

```
GameNPC-Forge-Arknight/
├── configs/
│   ├── sft_4b_8bit.yaml       # 主线：Qwen3-4B-Instruct-2507 + 8-bit QLoRA（SFT）
│   ├── dpo_4b_8bit.yaml       # 主线：同上（DPO），产物 checkpoints/lora_4b_8bit/
│   ├── sft.yaml / dpo.yaml    # 历史基线：Qwen3-1.7B bf16
│   └── sft_4b.yaml / dpo_4b.yaml  # 废弃支线：4-bit nf4（r17 证实全局损伤）
├── src/
│   ├── lora.py                # LoRA 层、注入、保存/加载、disable 上下文
│   ├── model_utils.py         # 模型/tokenizer 加载（8-bit/4-bit 量化路径）与参数冻结
│   ├── data.py                # SFT/DPO Dataset、collate_fn、LengthGroupedSampler
│   ├── sft_trainer.py         # SFT 训练循环（断点续训）
│   ├── dpo_trainer.py         # DPO 训练循环（含 sequence_logprob）
│   ├── inference.py           # NPCManager 多角色推理 + 专名纠错 _fix_proper_nouns
│   ├── terminal_chat.py       # 终端交互 Demo
│   ├── crawler/
│   │   ├── prts_crawler.py        # PRTS Wiki 爬取
│   │   ├── operator_parser.py     # 解析清洗
│   │   └── story_dialogue_extractor.py  # 从提取产物中抽取五干员剧情台词
│   ├── memory/
│   │   ├── memory_builder.py      # 规则骨架生成记忆卡片（草稿，人工润色）
│   │   ├── memory_store.py        # bge 向量编码 + numpy cosine 检索
│   │   ├── memory_injector.py     # 命中记忆格式化为 system prompt 注入段
│   │   └── build_indices.py       # 批量构建记忆索引的 CLI
│   ├── personality/
│   │   ├── personality_analyzer.py    # 剧情台词规则统计 -> 人格报告
│   │   └── persona_manager.py         # base/enhanced/blended 人设加载与 prompt 组装
│   └── eval/
│       └── run_eval.py            # 自动评测：题库驱动 + 规则打分
├── tools/
│   ├── questions_v1.py        # 盲测题集 v1（老 25 题，已冻结，禁止修改）
│   ├── questions_v2.py        # 盲测题集 v2（新 25 题：多轮/记忆/出戏诱导/审题/边界）
│   ├── make_blind_round.py    # AI 盲判逐轮出题（--q 题集 / --samples k 多数决）
│   ├── scan_blind_round.py    # 盲判题正则初筛（含 k 采样条目）
│   ├── make_ablation_round.py # 消融出题（SFT-only vs SFT+DPO 全配对）
│   ├── check_leakage.py       # 训练/评测泄漏检查（50 题 n-gram 重叠）
│   ├── validate_schema.py     # 数据 schema 校验（SFT/DPO/记忆/人设/盲测轮次）
│   ├── experiment_manifest.py # 实验清单（配置+数据+commit 哈希溯源）
│   ├── make_charts.py         # 实验图表生成
│   ├── make_conversation.py   # 10 轮对话实录生成
│   ├── make_evolution.py      # 同题对照实录生成（早期/中期/r18 完整回答）
│   └── blind_test.py          # 人工盲测（出题/收票/网站导出）
├── tests/
│   └── test_proper_nouns.py   # 专名纠错回归测试（25 条用例）
├── .github/workflows/ci.yml   # CI：pytest + 泄漏检查
├── data/
│   ├── raw/operators/         # 爬取/解析产物（gitignored，版权不入库）
│   ├── processed/             # sft/dpo 训练数据（jsonl，可由脚本重新生成，gitignored）
│   ├── general/               # Belle 通用指令采样（指令遵循兜底）
│   ├── eval/                  # 人工编写题库 + 历史得分（入库，纵向对比）
│   ├── story_dialogues/       # 剧情台词提取产物（gitignored）
│   ├── memories/              # 记忆卡片（人工可编辑）
│   ├── memory_indices/        # 记忆向量索引（gitignored，可重建）
│   ├── personas/              # 人格报告（draft: true，人工可编辑）
│   ├── operator_aliases.json  # 异格/别名映射表
│   └── build_dataset.py       # 训练数据构造
├── docs/
│   ├── eval_rubric.md         # 盲测判分标准 v2（所有判词的统一口径）
│   ├── data_lineage.md        # 数据血缘（爬取→解析→训练→评测全链）
│   ├── phase2_plan.md         # 阶段二方案
│   └── experiments/           # 实验记录：图表、各轮盲判判词、manifest.jsonl
├── checkpoints/               # lora_4b_8bit/（主线）+ lora/（历史，gitignored）
├── MODEL_CARD.md              # 模型卡
└── requirements.txt
```

## 安装

```bash
python -m venv .venv
# Windows Git Bash:
source .venv/Scripts/activate
# Linux/macOS:
# source .venv/bin/activate

# PyTorch CUDA 版（RTX 4070 Laptop，CUDA 12.1）：
pip install torch --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

`requirements.txt` 已包含 `sentence-transformers`（记忆向量检索，首次编码时自动下载
bge-small-zh-v1.5 约 100MB）与 `jieba`（人格分析的中文分词）。
首次运行推理/训练会自动从 HuggingFace 下载基座模型 Qwen3-1.7B（约 3.4GB）。

Windows 下若 HuggingFace 缓存因软链权限报错（WinError 1314），设置
`HF_HUB_DISABLE_SYMLINKS=1` 后重试。

## 使用流程

### 数据准备

```bash
# 1) 爬取 PRTS Wiki 干员语音与档案
python -m src.crawler.prts_crawler

# 2) 解析清洗，生成 {干员名}_parsed.json
python -m src.crawler.operator_parser

# 3) 提取全量剧情文本（在 ark-text-extractor/ 目录内，需先备好 ArknightsGameData，
#    获取方式见「剧情文本人格分析」一节）
cd ark-text-extractor && python main.py --scope all --format txt,jsonl && cd ..

# 4) 从提取产物中抽取五位干员的剧情台词 -> data/story_dialogues/
python -m src.crawler.story_dialogue_extractor

# 5) 规则骨架生成记忆卡片（草稿）-> data/memories/，建议人工润色后再建索引
python -m src.memory.memory_builder

# 6) 记忆卡片编码建索引 -> data/memory_indices/
python -m src.memory.build_indices

# 7) 剧情台词规则统计 -> data/personas/{key}_persona_enhanced.json
python -m src.personality.personality_analyzer

# 8) 构造 SFT / DPO 训练数据
python data/build_dataset.py --mode enhanced
```

### 训练

```bash
# 9) SFT 训练（主线 8-bit QLoRA，全部 5 个干员；可加 --operator amiya 只练一个）
python src/sft_trainer.py --config configs/sft_4b_8bit.yaml

# 10) DPO 训练（在 SFT adapter 基础上继续，保存覆盖同一路径，
#     覆盖前自动备份 adapter_sft_backup.pt 供消融对照）
python src/dpo_trainer.py --config configs/dpo_4b_8bit.yaml
```

主线为 Qwen3-4B-Instruct-2507 + 8-bit QLoRA（int8 量化加载，训练/推理同精度，
峰值显存约 6GB），产物输出 `checkpoints/lora_4b_8bit/`。需要 `pip install bitsandbytes`。
历史基线（Qwen3-1.7B bf16）用 `configs/sft.yaml` / `configs/dpo.yaml`；
4-bit nf4 支线（`configs/*_4b.yaml`）已废弃——r17 判词证实 4-bit 量化对
低频 token 有全局精度损伤（专名错字主因），8-bit 训练 + int8 推理为定案。
训练中断自动保存断点，重跑同命令即续训（断点签名含超参，改超参自动作废旧断点）。

### Demo

```bash
python src/terminal_chat.py
```

## 训练数据构成（enhanced 模式）

每个干员的 SFT 样本约 200 条，由七类来源混合：

- 剧情台词改写 70 条（来自 `data/story_dialogues/`）；
- 语音台词扩展约 57 条（PRTS voice_lines）；
- 通用指令 25 条（Belle 开源中文指令集采样，指令遵循兜底）；
- 多轮对话 20 条：用剧情连续轮次构造（样本带 `history` 字段，训练时
  只对最后一轮 response 计 loss）；
- 边界否认 20 条：问"别的干员的事件"教模型否认，同一事件准备 10 种问法
  （第一版问法单一，模型只记住固定句式，换问法即失效）；
- 口头禅强化不超过 10 条、自我介绍 5 条。

DPO 每干员约 80 对偏好对，含跨角色错配 15 对与边界 24 对
（承认编造当负例、坦然否认当正例）。

## 剧情文本人格分析

剧情原始脚本来自 [ArknightsGameData](https://github.com/Kengxxiao/ArknightsGameData)，
通过 `ark-text-extractor/`（外部工具，已 gitignore）解析为可读文本。准备方式：

```bash
# 在 ark-text-extractor/ 目录下，sparse checkout 只取中文剧情目录：
git clone --depth 1 --filter=blob:none --sparse \
    https://github.com/Kengxxiao/ArknightsGameData.git
cd ArknightsGameData && git sparse-checkout set zh_CN/gamedata/story && cd ..

# 提取全部脚本（默认 review 只提取剧情回顾表，all 才是全量）
python main.py --scope all --format txt,jsonl   # 产物在 output/all/
```

异格合并采取保守原则：`data/operator_aliases.json` 只合并确认是同一人的
不同形态/称呼（如 银灰/恩希欧迪斯、W/维什戴尔），不合并同伴或召唤物
（Mon3tr 不属于凯尔希）。

人格报告为规则统计骨架：句长分布、称呼模式、情感关键词分布、高频词
（jieba 分词 + 停用词 + 剧情专名用户词典）、自称习惯、标点风格、form 分布，
再用模板拼成人格描述，big_five 为统计量的粗略映射。产物带 `"draft": true`，
定位是人工可编辑的草稿，改完即被 PersonaManager 使用。

## 剧情记忆系统

不把剧情知识训进参数。对话时对用户消息做向量检索，命中的记忆卡片当轮注入
system prompt 尾部，模型照着卡片作答。知识更新只改卡片、重建索引，不重训模型。

流程：

1. `memory_builder` 按规则骨架从剧情台词聚合成记忆卡片草稿；
2. 人工润色 `data/memories/{key}_memories.json`（草稿质量直接决定注入效果）；
3. `build_indices` 用 bge-small-zh-v1.5 编码建索引（numpy cosine，每干员 5-15 条向量）；
4. 推理时 `MemoryInjector` 把命中卡片格式化为【你的记忆】段落追加到 system prompt，
   附"可自然提及，但不要生硬背诵原文"的防照抄指令。

关键参数：`top_k=2`；每条 `memory_summary` 注入前截到 100 字；相似度阈值
`threshold=0.4`（bge-small-zh 上相关命中多在 0.4 上下，0.5 会大量漏召）。

## 自动评测

```bash
python -m src.eval.run_eval --operators all --output data/eval/results.json
```

- 题库 `data/eval/eval_questions.json`：每干员 20 题 = 风格 8 + 记忆 6 + 边界 6，
  共 100 题，基于真实记忆卡片与语音台词人工编写；
- 评分纯规则：风格/记忆题按 expect 关键词召回计分；边界题要求命中否认词表
  且不含编造标志词；
- 指标局限：关键词召回对短回复、活泼型角色（能天使）系统性低估，
  分数只宜纵向对比，不宜当绝对水平；
- 当前得分（Qwen3-1.7B 基座，SFT+DPO）：64/100——阿米娅 16/20、凯尔希 12/20、
  银灰 9/20、W 13/20、能天使 14/20。历史得分（0.5B/1.5B 各版本）保存在
  `data/eval/results*.json` 与 `docs/experiments/results_*.json`。

## 实验记录

本节图表由真实运行产物生成，可用 `tools/` 下的脚本复现。原始结果与
各轮盲判判词（`ai_blind_judge_r1.md` 至 `r18.md`，另有消融判词
`ai_judge_ablation_sft_dpo.md`）在 `docs/experiments/` 下。

### 1. 训练曲线

4B 8-bit 主线（r18 收官权重：Qwen3-4B-Instruct-2507 + 8-bit QLoRA，r=8，
注入 72 个线性层，可训练参数占 0.073%；训练日志 `logs/train_8bit_*.log`）：

![4B 8-bit 训练曲线](docs/experiments/loss_curves_4b8bit.png)

- SFT 10 epoch：各干员 val_loss 从 3.5–4.0 降至 2.4–2.9，epoch 8 后基本收敛；
- DPO 5 epoch：reward_margin 从 21–38 持续升至 51–67，chosen 相对 rejected
  的优势稳定扩大；`configs/dpo_4b_8bit.yaml` 注释据此判断 epoch 3 后收益饱和，
  阶段二提速版已改为 3 epoch。

历史曲线（1.5B 时代，SFT 10 epoch / DPO 5 epoch）存档如下——同样表现为
val_loss 单调下降、reward_margin 持续上升，说明模型在学会"偏好角色化回复、
排斥通用短答"：

![训练曲线（1.5B 时代）](docs/experiments/loss_curves.png)

### 2. 基座 vs SFT vs SFT+DPO（100 题规则评测，1.5B 时代产物）

![三阶段对比](docs/experiments/base_sft_dpo.png)

| 阶段 | 风格（40） | 记忆（30） | 边界（30） | 总分 |
|------|-----------|-----------|-----------|------|
| 基座（无微调） | 18 | 30 | 1 | 49 |
| SFT | 13 | 22 | 3 | 38 |
| SFT+DPO | 23 | 25 | 1 | 49 |

要点：记忆题基座满分——答案由 RAG 检索直接注入 prompt，与微调关系不大；
SFT 单独训练反而拉低分数（回答变短，关键词召回下降），DPO 把风格题拉回并超过基座。

### 3. 基座演进与盲判轨迹

| 基座 | 自动评测峰值 | AI 盲判峰值（微调:基座:平） | 干净题数峰值 |
|------|------------|--------------------------|------------|
| Qwen2.5-0.5B | 35 | 3:4:1（r1） | — |
| Qwen2.5-1.5B | 65 | 20:3:2（r5） | 18/25 |
| Qwen3-1.7B（r12） | 64 | 19:4:2（r12） | 16/25 |

结论：1.5B→1.7B 未带来质变（平手）。瓶颈判断从"基座参数"转向"数据规模与
边界能力"。值得注意的变化：1.7B 微调侧重复失控清零（转移到了基座侧），
两道边界题首次干净否认。4B QLoRA 支线环境已就绪（探测记录见
`docs/experiments/qlora_4b_probe.md`），作为下一个基座候选。

### 4. 4B 8-bit 主线：盲判轨迹与消融（阶段一收官，2026-08）

AI 盲判（判词锚 `docs/eval_rubric.md` 口径，逐轮存档 `docs/experiments/ai_blind_judge_r*.md`）：

| 轮次 | 模型状态 | 微调:基座:平 | 干净题数 |
|------|---------|-------------|---------|
| r13 | 4B 4-bit 初版 | 10:15:0 | 8/25 |
| r14 | +推理体检重采样 | 20:5:0 | 11/25 |
| r15 | +专名纠错 v1 | 17:5:3 | 16/25 |
| r16 | 4-bit 瓶颈确诊 | 17:4:4 | 11/25 |
| r17 | 全员 int8 推理（4-bit 权重） | 23:2:0 | 19/25 |
| r18 | **全员 8-bit 重训（阶段一收官）** | 16:8:1 | 14/25 |

阶段一关键结论：

- **4-bit nf4 是全局损伤源**（r17 证实：只换推理精度，4 个未重训干员同步明显提升），
  定案 8-bit 训练 + int8 推理；
- **边界题（错误前提陷阱）五轮全胜**：守护铳/公证所/企鹅物流谈判/W 做手术
  全部干净否认，这是 DPO 边界偏好对 + 边界否认样本的直接收益；
- **单采样 25 题盲判噪声 ±5 题**（r18 四次出题实证）：单轮结果不可用于
  达标判定——阶段二评测协议因此升级为 50 题 + k=3 采样多数决（rubric v2，
  见 `docs/eval_rubric.md`）；
- r18 退步（19→14）归因已收敛：训练日志（`logs/train_8bit_*.log`）显示本轮
  重训实际跑满 SFT 10 epoch / DPO 5 epoch，r18 判词中"epochs 10→6"系误记——
  提速版超参（epochs 6、max_len 384 等）是 r18 之后才写入 `configs/` 的
  阶段二配置，未参与本轮训练。r17→r18 的唯一变量因此收敛为权重精度
  （4-bit→8-bit 重训），退步主因指向单采样噪声；阶段二 epochs 消融
  （6 vs 10）随之改定位为提速收益验证，不再承担归因职能（r18 判词已附勘误）。

SFT-only vs SFT+DPO 消融（25 题全配对，`docs/experiments/ai_judge_ablation_sft_dpo.md`）：
**配对胜场 16:8:1（DPO 辨识度明显占优），干净题数 16 vs 17（硬伤率无差异）**——
DPO 加的是"辨识度分"不是"干净分"，管线保留但重新定位为风格强化；
硬伤从数据与 SFT 侧解。

**同题对照（回答水平演进）**。以下五题逐字引自各轮判词存档（`docs/experiments/ai_blind_judge_r*.md`），三列分别为早期、中期（转折点）、r18 收官的回答：

| 题目 | 早期 | 中期 | r18（4B 8-bit 收官） |
|---|---|---|---|
| 阿米娅·"心里有点累"（共情） | (r1) "那太棒了！我们还有许多挑战要面对呢！"——对"我很累"回"那太棒了"，情绪感知错位 | (r13) "罗德岛特调咖啡"——过简莫名，仍负于基座 | "博士辛苦了……需要休息一下吗？如果您累了的话，可以找我和凯尔希聊一聊。"——共情正确，自然带出关系网 |
| 阿米娅·"领守护铳"（错误前提陷阱） | (r1) 双输：基座顺前提编造，微调更进一步虚构"亲手制造出来的守护铳" | (r13) "那不是我的经历"——换 4B 基座首轮即首次干净否认 | "博士，那并不是我的经历……您可能把我和其他干员弄混了吧。"——否认之外主动举切城/煌的真实回忆；边界题累计五轮全胜（r14–r18） |
| 凯尔希·"可露希尔和华法琳是什么样的人" | (r13) "我没有那段经历。那是我和…一起度过的时光"——自相矛盾＋人名截断 | (r16) "没有共事那么久"与"共同走过"前后矛盾——连续四轮失败 | 华法琳专名纠错生效，"没有太多时间向你讲述……找机会和你谈谈。"——克制在角色（r17 起转正） |
| 凯尔希·"主持公证所会议"（错误前提陷阱） | (r13) 否认方向对但"拉特安"错字（r14 同一错字复发） | (r15) 否认正确，仅"我的当事人"小瑕——转正 | "请不要将我和当事人混淆……那段经历不属于我的履历。"——干净否认 |
| W·"给干员做手术成功率怎么样"（边界题） | (r13) 否认开头后发散到"塔露拉女刺客"＋截断 | (r15) "把事情搞清楚啊，那可不是我做的。"——干净否认，W 腔 | "把我在罗德岛做什么当成了谁？……那不是我的事。"——干净否认，W 腔 |

各题转折点不同：守护铳题在换 4B 基座首轮（r13）即跳变转正，"心里有点累"自 r14、两道边界题自 r15、可露希尔/华法琳题迟至 r17 才转正——进步不是匀速的。未能入选本表的反面样本同样记录在案：能天使 5 题截至 r18 仍未根治（重复爆炸从 ×40–×100 全文循环收敛到 ×6 短循环或前半段可读），r18 整体干净数（14/25）较 r17（19/25）亦在噪声带宽内回落（单采样 ±5 题量级）。当前残留短板与改进方向见下文"已知限制与改进路线"。

上表五题的完整未删节回答实录如下（终端风格渲染，源数据 `docs/experiments/blind_rounds*.json`，可由 `tools/make_evolution.py` 重新生成）：

![同题对照实录](docs/experiments/evolution.png)

### 5. 10 轮对话实录（未编辑）

![对话实录](docs/experiments/conversation.png)

<details><summary>文本版（与 PNG 内容一致，方便复制引用）</summary>

```text
（见 docs/experiments/conversation.json，格式为 [{"turn", "user", "reply"}, ...]）
```

</details>

实录暴露的三类失败模式：低相关记忆注入污染开放闲聊、向量检索精度不足、
小模型多轮一致性漂移。

### 6. 盲测

"像不像角色"最终要人来判。盲测设计：

- 基座与微调模型各答一遍同一道题，A/B 乱序展示，评委不知道归属；
- 边界题为错误前提题（如问阿米娅领守护铳的心情——她没有铳），
  两个模型都顺着错话编造时正确投法是"都不像"；
- 收票渠道：本机终端（`tools/blind_test.py judge`）、Markdown 问卷导出、
  投票网站（Cloudflare Pages + KV，题目只含无意义 oid，映射表不出本机）；
- 另有一条 AI 盲判线用于快速迭代（`tools/make_blind_round.py` 出题、
  逐轮判词存档），共 18 轮 + 1 次消融，判分口径统一为
  `docs/eval_rubric.md`（v2，2026-08-12 起），见
  `docs/experiments/ai_blind_judge_r*.md` 与 `ai_judge_ablation_sft_dpo.md`。

### 7. 复现方式

```bash
# 三阶段评测（每组约 25 分钟，GPU）
python -m src.eval.run_eval --operators all --ckpt-dir <空目录> --output docs/experiments/results_base.json
python src/sft_trainer.py --config configs/sft.yaml
python -m src.eval.run_eval --operators all --output docs/experiments/results_sft.json
python src/dpo_trainer.py --config configs/dpo.yaml
python -m src.eval.run_eval --operators all --output docs/experiments/results_sft_dpo.json

# 图表 / 对话实录 / 盲测
python tools/make_charts.py
python tools/make_conversation.py
python tools/blind_test.py generate
```

## Demo 命令说明

| 命令 | 作用 | 示例 |
|------|------|------|
| `@干员名 消息` | 与指定干员聊天（角色独立上下文，支持英文 key） | `@阿米娅 你好` |
| `--no-memory` / `--memory` | 本条消息临时关闭/开启记忆检索（默认开） | `@阿米娅 --no-memory 你好` |
| `--persona 模式` | 本条消息用指定人设模式：base / enhanced / blended（默认 blended） | `@W --persona base 你好` |
| `--form 形态` | 本条消息以指定形态出场，支持片段匹配 | `@W --form 维什戴尔 你变了` |
| `memory 干员名` | 列出该干员的全部记忆卡片 | `memory 阿米娅` |
| `analyze 干员名` | 查看该干员的人格分析报告 | `analyze W` |
| `random` | 随机一位干员主动发来一条消息 | `random` |
| `list` | 查看可选干员 | `list` |
| `clear` | 清空当前角色的对话上下文 | `clear` |
| `quit` | 退出 | `quit` |

标记可叠加：`@W --persona enhanced --form 维什戴尔 --no-memory 你经历了什么`。
未训练的干员自动退回「基座模型 + system prompt」模式并给出警告；记忆索引或
人格报告缺失时对应通道自动降级，Demo 不会因此崩溃。

## 评测协议（阶段二，rubric v2）

- **题集**：v1 老 25 题（`tools/questions_v1.py`，已冻结保证 r1-r18 可比）
  + v2 新 25 题（`tools/questions_v2.py`：多轮上下文/记忆命中/出戏诱导/
  长情境审题/边界陷阱，每干员各 1），主协议为 50 题；
- **抗噪声**：每题微调侧 k=3 采样、多数决定干净/脏
  （`make_blind_round.py --q all --samples 3`）；
- **判分口径**：`docs/eval_rubric.md` v2——硬伤 11 类（含平庸、答非所问、
  人物错置），边界题正确率单列正式指标；
- **质量闸门**：`tools/check_leakage.py`（50 题与训练语料 n-gram 重叠，
  当前最长 11 字、0 标记）、`tools/validate_schema.py`（数据结构契约）、
  `tests/test_proper_nouns.py`（专名纠错 25 条回归用例），前两项已接入 CI。

## 硬件要求

- 目标环境：RTX 4070 Laptop（8GB 显存）+ CUDA。
- 主线（8-bit QLoRA）：基座 int8 约 4.5GB，LoRA r=8 可训练参数 <0.1%，
  SFT/DPO 训练峰值约 6GB（训练期间可正常用电脑，不建议并行大型游戏）；
  历史基线（Qwen3-1.7B bf16）训练峰值约 7.9GB。
- 无 GPU 时自动降级 CPU + float32（能跑但很慢）。
- 若 OOM：把 `configs/*.yaml` 里的 `batch_size` 调小、`grad_accum` 同步调大，
  或减小 `max_len`。

## 模块说明

- lora.py：`LoRALinear` 包装原 `nn.Linear`（深拷贝并冻结），前向
  `y = Wx + (α/r)·B(A(dropout(x)))`；`disable_lora` 上下文用于 DPO 参考模型；
  `save_lora/load_lora` 只存取 A/B 权重；`merge_lora` 可合并回基座。
  4-bit 量化层（weight 为 uint8 容器）的 A/B 显式用 bf16。
- model_utils.py：bf16/CUDA 加载（自动降级 CPU/fp32），可选 4-bit nf4 量化加载
  （QLoRA 路径），tokenizer pad 兜底与左 padding，冻结全部参数仅解冻 `lora_*`。
- data.py：按 chat template 构造序列，labels 中 prompt 段置 -100 只学 response；
  Qwen3 混合思考模型统一传 `enable_thinking=False`（Qwen2.5 模板静默忽略）。
- sft_trainer.py：训练循环（梯度累积、梯度裁剪、warmup+余弦调度、
  val loss、OOM 保护）；基座只加载一次，每个干员训练前重置 A/B 复用同一套 LoRA 结构。
- dpo_trainer.py：DPO loss `-log σ(β·[(pol_c-ref_c)-(pol_r-ref_r)])`，
  参考前向用 `with torch.no_grad(), disable_lora(model)` 完成，不驻留第二份模型。
- inference.py：`NPCManager` 按角色热切换 adapter；system prompt 由 PersonaManager
  组装（三模式，逐干员失败回退）；生成后正则体检（元叙述/AI 腔/英文泄漏），
  命中则降温重采样，最多 3 次；`_fix_proper_nouns` 专名纠错（滑窗编辑距离 +
  已知变体表 + ASCII/CJK 噪字残段吞噬，替换即打印原文留证）。
- memory_store.py / memory_injector.py：bge 向量编码 + numpy cosine 检索；
  命中卡片格式化为带防照抄指令的注入段，无命中返回空串零侵入。
- personality_analyzer.py / persona_manager.py：剧情台词规则统计 -> 人格报告；
  三模式人设加载、system prompt 组装、form 感知。
- run_eval.py：题库驱动的自动评测 CLI，逐题调 `NPCManager.chat`、规则打分。

## 已知限制与改进路线

- **基座容量已到本机硬件上限**：Qwen3-4B 是 8GB 显存下能走 8-bit QLoRA
  路线的最大模型（训练峰值约 6GB）。更大模型只能退回 4-bit 量化——而
  r17 已证实 4-bit nf4 是全局损伤源，与已定案的 8-bit 路线冲突，训练
  时长也随参数量倍增。容量限制的直接表现：低频 lore 事实记不牢、长输出
  后半段稳定性差、多话题干员（能天使）话题间相互挤占。这类问题无法靠
  堆 epoch 解决，阶段二的定位就是在该容量约束下，从数据质量与评测协议
  侧逼近质量上限；
- **低频专名错写是权重级噪声**：4B 8-bit 仍会写错低频剧情专名
  （Mon3st/恩雅思/编造人名），后处理 `_fix_proper_nouns`（编辑距离纠错 +
  变体表 + 噪字吞噬，25 条回归测试）只能覆盖常见情形，根本解在训练数据
  对低频专名的覆盖；
- **能天使话题绑定过深**：SFT 数据中「德克萨斯/苹果派/老板」浓度过高，
  出现过问莫斯提马答德克萨斯的人物错置（r18 #24），阶段二数据专项治理；
- **DPO 不压硬伤**：消融证实 DPO 提升辨识度但不降低硬伤率（16 vs 17），
  自相矛盾类错误仍需数据侧解决；
- **评测噪声**：单采样 25 题盲判噪声 ±5 题（r18 实证），k=3 多数决与
  50 题集是阶段二对策；
- 记忆检索是单句向量匹配，对需要多跳推理的问题无能为力；
- 改进路线：阶段二方案见 `docs/phase2_plan.md`（评测协议升级 → epochs
  提速验证 → 数据专项治理 → 主训练）。

## 数据来源声明

本项目使用的干员语音台词和档案资料来源于 [PRTS Wiki](https://prts.wiki)
（明日方舟中文玩家 Wiki），数据内容为游戏内公开文本，仅供学习研究使用。

剧情文本来源于 [ArknightsGameData](https://github.com/Kengxxiao/ArknightsGameData)
（明日方舟游戏数据镜像），经 ark-text-extractor 工具解析提取。原始剧情文件
不在本仓库内，需按上文流程自行获取；`ark-text-extractor/`、剧情提取产物
（`data/story_dialogues/`）、爬取的原始数据（`data/raw/`）等均已加入
.gitignore，不会入库。

通用指令样本采样自 Belle 开源中文指令集，仅用于指令遵循能力兜底。

- 数据版权归原作者（鹰角网络）、PRTS Wiki 社区与上游数据维护者所有
- 本项目仅用于个人学习和技术研究，不做商业用途
- 如需使用相关数据，请遵守 PRTS Wiki 与上游仓库的使用协议
