# GameNPC-Forge · 明日方舟干员 AI 对话系统

基于 PyTorch 手写 LoRA + DPO 的《明日方舟》干员角色扮演对话系统。
以 Qwen3-1.7B 为基座，为阿米娅、凯尔希、银灰、W、能天使五位干员
各训练一个独立的 LoRA adapter，并通过终端 Demo 实现多角色切换对话与干员主动消息。

不依赖 HuggingFace Trainer / TRL / peft，LoRA 注入、SFT 训练循环、
DPO loss、参考模型零显存技巧全部手写实现，transformers 仅用于
`AutoModelForCausalLM` / `AutoTokenizer`。

系统按三个通道拆分（小模型容量有限，三个问题分开解）：

- 风格进参数：LoRA + DPO 训练，让模型学会角色的说话风格；
- 人格进 system prompt：对全部剧情台词做规则统计，生成人格分析报告，
  由 PersonaManager 组装进 system prompt；
- 知识进 prompt 动态段：剧情记忆卡片用 bge 向量检索，命中后当轮注入
  system prompt——检索注入而非训练，训练成本与知识更新解耦。

## 目录结构

```
GameNPC-Forge-Arknight/
├── configs/
│   ├── sft.yaml               # SFT 超参（基座 Qwen3-1.7B，bf16）
│   ├── dpo.yaml               # DPO 超参（与 sft.yaml 同基座）
│   ├── sft_4b.yaml            # 支线：Qwen3-4B-Instruct-2507 + 4-bit QLoRA
│   └── dpo_4b.yaml            # 支线：同上，产物输出 checkpoints/lora_4b/
├── src/
│   ├── lora.py                # 手写 LoRA 层、注入、保存/加载、disable 上下文
│   ├── model_utils.py         # 模型/tokenizer 加载（含 4-bit QLoRA 路径）与参数冻结
│   ├── data.py                # SFT/DPO Dataset 与 collate_fn
│   ├── sft_trainer.py         # 手写 SFT 训练循环
│   ├── dpo_trainer.py         # 手写 DPO 训练循环（含 sequence_logprob）
│   ├── inference.py           # NPCManager 多角色推理（adapter/人设/记忆集成）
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
│   ├── make_charts.py         # 实验图表生成
│   ├── make_conversation.py   # 10 轮对话实录生成
│   ├── blind_test.py          # 人工盲测（出题/收票/网站导出）
│   ├── make_blind_round.py    # AI 盲判逐轮出题（--fresh-base 换基座重跑基座答案）
│   └── scan_blind_round.py    # 盲判题正则初筛
├── data/
│   ├── raw/operators/         # 爬取/解析产物（gitignored，版权不入库）
│   ├── processed/             # sft/dpo 训练数据（jsonl，可由脚本重新生成，gitignored）
│   ├── general/               # Belle 通用指令采样（指令遵循兜底）
│   ├── eval/                  # 手写题库 + 历史得分（入库，纵向对比）
│   ├── story_dialogues/       # 剧情台词提取产物（gitignored）
│   ├── memories/              # 记忆卡片（人工可编辑）
│   ├── memory_indices/        # 记忆向量索引（gitignored，可重建）
│   ├── personas/              # 人格报告（draft: true，人工可编辑）
│   ├── operator_aliases.json  # 异格/别名映射表
│   └── build_dataset.py       # 训练数据构造
├── docs/experiments/          # 实验记录：图表、各轮盲判判词、结果 json
├── checkpoints/lora/{key}/    # 每干员一个 LoRA adapter（gitignored）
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
# 9) SFT 训练（全部 5 个干员；可加 --operator amiya 只练一个）
python src/sft_trainer.py --config configs/sft.yaml

# 10) DPO 训练（在 SFT adapter 基础上继续，保存覆盖同一路径）
python src/dpo_trainer.py --config configs/dpo.yaml
```

4B QLoRA 支线（实验性）：换用 `configs/sft_4b.yaml` / `configs/dpo_4b.yaml`，
基座为 Qwen3-4B-Instruct-2507，4-bit nf4 量化加载（约 2.7GB 显存），
产物输出到 `checkpoints/lora_4b/` 与主线隔离。需要 `pip install bitsandbytes`。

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
  共 100 题，基于真实记忆卡片与语音台词手写；
- 评分纯规则：风格/记忆题按 expect 关键词召回计分；边界题要求命中否认词表
  且不含编造标志词；
- 指标局限：关键词召回对短回复、活泼型角色（能天使）系统性低估，
  分数只宜纵向对比，不宜当绝对水平；
- 当前得分（Qwen3-1.7B 基座，SFT+DPO）：64/100——阿米娅 16/20、凯尔希 12/20、
  银灰 9/20、W 13/20、能天使 14/20。历史得分（0.5B/1.5B 各版本）保存在
  `data/eval/results*.json` 与 `docs/experiments/results_*.json`。

## Experiments（实验记录）

本节图表由真实运行产物生成，可用 `tools/` 下的脚本复现。原始结果与
各轮盲判判词（`ai_blind_judge_r1.md` 至 `r12.md`）在 `docs/experiments/` 下。

### 1. 训练曲线

![训练曲线](docs/experiments/loss_curves.png)

SFT 10 epoch 各干员 val_loss 单调下降；DPO 5 epoch reward_margin 持续上升，
说明模型在学会"偏好角色化回复、排斥通用短答"。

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

### 4. 10 轮对话实录（未编辑）

![对话实录](docs/experiments/conversation.png)

<details><summary>文本版（与 PNG 内容一致，方便复制引用）</summary>

```text
（见 docs/experiments/conversation.json，格式为 [{"turn", "user", "reply"}, ...]）
```

</details>

实录暴露的三类失败模式：低相关记忆注入污染开放闲聊、向量检索精度不足、
小模型多轮一致性漂移。

### 5. 盲测

"像不像角色"最终要人来判。盲测设计：

- 基座与微调模型各答一遍同一道题，A/B 乱序展示，评委不知道归属；
- 边界题为错误前提题（如问阿米娅领守护铳的心情——她没有铳），
  两个模型都顺着错话编造时正确投法是"都不像"；
- 收票渠道：本机终端（`tools/blind_test.py judge`）、Markdown 问卷导出、
  投票网站（Cloudflare Pages + KV，题目只含无意义 oid，映射表不出本机）；
- 另有一条 AI 盲判线用于快速迭代（`tools/make_blind_round.py` 出题、
  逐轮判词存档），共 12 轮，见 `docs/experiments/ai_blind_judge_r*.md`。

### 6. 复现方式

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

## 硬件要求

- 目标环境：RTX 4070 Laptop（8GB 显存）+ CUDA，bf16。
- 实测：Qwen3-1.7B bf16 约 3.4GB，LoRA r=8 可训练参数 <0.1%，
  SFT/DPO 训练全程峰值约 7.9GB（贴近上限，训练期间建议关闭游戏等占显存程序）；
  无 GPU 时自动降级 CPU + float32（能跑但很慢）。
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
- sft_trainer.py：手写训练循环（梯度累积、梯度裁剪、warmup+余弦调度、
  val loss、OOM 保护）；基座只加载一次，每个干员训练前重置 A/B 复用同一套 LoRA 结构。
- dpo_trainer.py：手写 DPO loss `-log σ(β·[(pol_c-ref_c)-(pol_r-ref_r)])`，
  参考前向用 `with torch.no_grad(), disable_lora(model)` 完成，不驻留第二份模型。
- inference.py：`NPCManager` 按角色热切换 adapter；system prompt 由 PersonaManager
  组装（三模式，逐干员失败回退）；生成后正则体检（元叙述/AI 腔/英文泄漏），
  命中则降温重采样，最多 3 次。
- memory_store.py / memory_injector.py：bge 向量编码 + numpy cosine 检索；
  命中卡片格式化为带防照抄指令的注入段，无命中返回空串零侵入。
- personality_analyzer.py / persona_manager.py：剧情台词规则统计 -> 人格报告；
  三模式人设加载、system prompt 组装、form 感知。
- run_eval.py：题库驱动的自动评测 CLI，逐题调 `NPCManager.chat`、规则打分。

## 已知限制与改进路线

- 虚假前提识别（边界题）跨角色泛化仍弱：1.7B 上两道边界题首次干净否认，
  但自动评测边界分项仍在低位，样本不足以下结论；
- 活泼型角色的风格评分被指标低估（见「自动评测」的指标局限）；
- 微调侧偶发人名/性别 lore 小错（如把红、赫德雷的性别搞错）；
- 记忆检索是单句向量匹配，对需要多跳推理的问题无能为力；
- 改进路线：4B QLoRA 全链（配置已就绪）、训练数据扩容（剧情对话增强）、
  更强基座 API 蒸馏数据。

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
