# -*- coding: utf-8 -*-
"""
模块 6：多角色推理

NPCManager 负责：
    - 启动时加载一次基座模型 + tokenizer，并读取每个干员的
      data/raw/operators/{中文名}_parsed.json 构造 system prompt；
    - load_operator(key) 按需热切换 LoRA adapter（apply_lora 只做一次，
      之后切换角色只是 load_state_dict 覆盖 A/B，开销极小）；
    - chat() 维护多轮对话并按 chat template 生成回复；
    - proactive_message() 从该角色台词里随机挑一条作为主动消息；
    - 记忆系统（模块 13/14）：chat() 时按需检索该干员的剧情记忆，
      把命中结果格式化后追加到 system prompt 尾部（无命中则原样，零侵入）。

adapter 切换逻辑：
    - 当前角色有 checkpoints/lora/{key}/ -> 加载其 A/B 权重（enabled=True）；
    - 当前角色没有 adapter -> 用 disable_lora 包住生成，退化为纯基座 + system prompt，
      并给出"未训练"警告。

记忆加载逻辑：
    - MemoryStore 按干员懒加载；索引文件（data/memory_indices/{key}.npy +
      {key}_meta.json）不存在时打印一次中文警告，该干员走无记忆模式，绝不崩溃。
"""

import json
import random
import re
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch

# 推理 v5 回复体检模式：命中任一即视为"系统错误"，触发降温重采样。
# 覆盖 r3-r9 判词中实际出现过的随机性错误类别：
#   - 元叙述/剧情文件编号：act9d006、story_kalts_1_1、level_main_…
#   - 注入格式泄漏：（相关的人：…）
#   - AI 腔/系统腔：作为一个人工智能、语言模型、知识库
#   - 整句英文出戏（连续 12 个以上英文字母词）
_BAD_PATTERNS = re.compile(
    r"act\d\w*\d|story_\w+|level_\w+|（相关的人|作为一个人工智能|人工智能语言模型"
    r"|语言模型|知识库|知识图谱"
    r"|第\d+章"  # r10 补漏：模型从训练 prompt 情境里学会了背章节号（"第15章"）
)

_ASCII_LETTER = re.compile(r"[A-Za-z]")

# 迭代 1（r13 判词后）：中文重复失控检测。
# r13 暴露 v6 体检盲区——能天使「老板！×100」、银灰同句复读、排比爆炸
# （「没当过…没当过…」×40）全部放行。三档检测：
_REPEAT_CONSECUTIVE = re.compile(r"(.{2,20}?)\1{3,}", re.S)  # 同片段连续 ≥4 次
_REPEAT_SPLIT = re.compile(r"[，。！？!?,…~～\n—\"'（）()、；;：:]")


def _has_repetition(reply: str) -> bool:
    """重复失控三档检测，命中任一判 True。

    1. 同一 2-20 字符片段连续出现 ≥4 次（「老板！老板！老板！…」）；
       阈值 4 而非 3：三连「哈哈哈」算角色笑，四连以上基本是失控；
    2. 按标点切分后，同一 ≥4 字分句全文出现 ≥3 次（同句复读）；
    3. 长回复（>80 字）中某 3 字片段出现 ≥6 次（排比式爆炸，分句各不同
       但共享前缀，前两档抓不到）。
    """
    if _REPEAT_CONSECUTIVE.search(reply):
        return True
    clauses = [c.strip() for c in _REPEAT_SPLIT.split(reply) if len(c.strip()) >= 4]
    if clauses and Counter(clauses).most_common(1)[0][1] >= 3:
        return True
    if len(reply) > 60:
        trigrams = Counter(reply[i:i + 3] for i in range(len(reply) - 2))
        if trigrams.most_common(1)[0][1] >= 6:
            return True
    return False


def _truncate_at_repetition(reply: str) -> str:
    """截断到重复失控的起点，保住爆炸前的可读内容（迭代 2 兜底用）。

    取三种重复模式的最早发作点：
    1. 连续重复：第一个 _REPEAT_CONSECUTIVE 命中的起点；
    2. 同句复读：最高频分句（≥3 次）的第 2 次出现位置；
    3. 排比爆炸：最热 3 字片段（≥6 次）的第 4 次出现位置。
    截断后若末尾是不完整分句（非标点结尾），回退到上一个句读点。
    """
    cuts = []
    m = _REPEAT_CONSECUTIVE.search(reply)
    if m:
        cuts.append(m.start())

    clauses = [c.strip() for c in _REPEAT_SPLIT.split(reply) if len(c.strip()) >= 4]
    if clauses:
        top, cnt = Counter(clauses).most_common(1)[0]
        if cnt >= 3:
            first = reply.find(top)
            second = reply.find(top, first + len(top))
            if second != -1:
                cuts.append(second)

    if len(reply) > 60:
        trigrams = Counter(reply[i:i + 3] for i in range(len(reply) - 2))
        top3, cnt3 = trigrams.most_common(1)[0]
        if cnt3 >= 6:
            pos, occurrences = 0, 0
            while occurrences < 3:  # 找到第 4 次出现的位置
                pos = reply.find(top3, pos)
                if pos == -1:
                    break
                occurrences += 1
                if occurrences == 3:
                    nxt = reply.find(top3, pos + 1)
                    if nxt != -1:
                        cuts.append(nxt)
                    break
                pos += 1

    if not cuts:
        return reply
    cut = min(cuts)
    head = reply[:cut].rstrip()
    # 末尾不是句读符号则回退到上一个句读点，避免半句话
    if head and head[-1] not in "。！？!?\n":
        for sep in ("。", "！", "？", "!", "?", "\n", "…", "~", "～"):
            idx = head.rfind(sep)
            if idx > 0:
                head = head[:idx + 1]
                break
    return head or reply


# 迭代 3（r15 判词后）：剧情专名纠错词典。
# r15 确诊新主错类——低频专名错字（特蕾西亚/拉特安/德克萨克斯/卡兹戴），
# 1.7B bf16 时代无此现象，疑似 4-bit nf4 量化对低频 token 的精度损伤。
# 三档温度重采样对系统性错字无效，改为后处理编辑距离 ≤1 近形自动改正。
# 只收 ≥3 字的专名（2 字名如「霜星」编辑距离 1 的误伤面太大）。
_PROPER_NOUNS = [
    "特蕾西娅", "维什戴尔", "恩希欧迪斯", "可露希尔", "德克萨斯", "莫斯提马",
    "卡兹戴尔", "拉特兰", "谢拉格", "罗德岛", "萨卡兹", "弑君者", "塔露拉",
    "赫德雷", "伊内丝", "华法琳", "蕾缪安", "诺希斯", "阿米娅", "凯尔希",
    "能天使", "整合运动", "喀兰贸易", "企鹅物流", "苹果派", "Mon3tr",
]

# r18 判词后补充：模型实际产出过的、编辑距离为 2 的错写（le1 滑窗够不着），
# 逐条收录显式映射。不放开 le2 通用规则——「整合资源」与「整合运动」的
# 汉明距离也是 2，放开必然误伤正常文本。
_PROPER_NOUN_VARIANTS = {
    "特蕾茜亚": "特蕾西娅",  # r18 #10：茜/西 + 亚/娅 两字同错
}


def _edit_distance_le1(a: str, b: str) -> bool:
    """a 与 b 的编辑距离是否恰好为 1（替换/插入/删除单字符）。"""
    la, lb = len(a), len(b)
    if a == b or abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(1 for x, y in zip(a, b) if x != y) == 1
    if la < lb:  # 保证 a 是较长的那个
        a, b, la, lb = b, a, lb, la
    i = j = 0
    skipped = False
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            i += 1
        else:
            return False
    return True


def _swallow_residue(chars: str, i: int) -> int:
    """替换修复后吞掉紧随的短 ASCII 字母残段（≤3 字母且后接非字母数字）。

    r18 四验：模型把「特蕾西娅」写成「特蕾西ńska」，4 字窗口 le1 换掉
    「特蕾西ń」后残段「ska」幸存，拼成「特蕾西娅ska」。只在替换路径
    调用（精确匹配不动——「能天使啊」的语气词是正常文本）；限 ≤3 字母
    且后面不是字母/数字，确保吞的是碎片而不是完整英文单词。
    """
    j = i
    while j < len(chars) and chars[j].isascii() and chars[j].isalpha():
        j += 1
    if 0 < j - i <= 3 and (j >= len(chars) or not (chars[j].isascii() and chars[j].isalnum())):
        return j
    return i


def _fix_proper_nouns(reply: str) -> str:
    """滑窗扫描：与词典中某专名编辑距离恰为 1 的片段替换为该专名。

    每个位置先做精确匹配（命中原样保留并跳过），再按 n+1 → n → n-1
    顺序检查窗口（n = 专名长度，先长后短：「德克萨克斯」必须先以
    n+1 窗口整体命中，否则会被 n 窗口截成「德克萨斯」+残留「斯」）。
    三道防误伤：
    - 精确优先：正常出现的专名（如「能天使啊」「罗德岛。」里的专名）
      先被整段吞掉，不会触发 n+1 窗口把尾字吃掉；
    - n+1 窗口若去掉首字即为专名（如「在拉特兰」），跳过——真实错字
      几乎不会是在专名正前方多插一字；
    - n-1 窗口若是专名的前缀（如「特蕾西」「卡兹戴」），跳过——这种
      情况多半是专名最后一个字本身是错字（「特蕾西亚」），应由 n 窗口
      整体处理；宁可漏修「卡兹戴」这类词尾缺字，也不制造乱改。
    编辑距离为 2 的已知错写（le1 够不着）在精确匹配之后、滑窗之前
    走 _PROPER_NOUN_VARIANTS 显式映射整体替换，不放开 le2 通用规则。
    """
    chars = reply
    out = []
    i = 0
    while i < len(chars):
        exact = next((noun for noun in _PROPER_NOUNS if chars.startswith(noun, i)), None)
        if exact is not None:
            end = i + len(exact)
            if any(ord(c) < 128 for c in exact):
                # 含 ASCII 的专名（Mon3tr）紧跟多余字母/数字串，是量化噪字，
                # 整串吞掉（r18 实证：模型会连噪两个字符，Mon3tree 吞一个
                # 仍剩 Mon3tre）。CJK 专名不走这条——「能天使啊」的语气词
                # 是正常文本。
                while end < len(chars) and chars[end].isascii() and chars[end].isalnum():
                    end += 1
            out.append(exact)
            i = end
            continue
        # 已知变体直查（编辑距离 2 的实错收录表），命中直接整体替换
        variant = next((v for v in _PROPER_NOUN_VARIANTS if chars.startswith(v, i)), None)
        if variant is not None:
            out.append(_PROPER_NOUN_VARIANTS[variant])
            i += len(variant)
            i = _swallow_residue(chars, i)
            continue
        replaced = False
        for noun in _PROPER_NOUNS:
            n = len(noun)
            for wlen in (n + 1, n, n - 1):
                if wlen < 2 or i + wlen > len(chars):
                    continue
                window = chars[i:i + wlen]
                if wlen == n + 1 and window[1:] == noun:
                    continue  # 前缀多一字（「在拉特兰」），不是错字
                if wlen == n - 1 and noun.startswith(window):
                    continue  # 专名前缀，留给 n 窗口处理或放弃
                if (wlen == n and window[1:] == noun[1:]
                        and any(other.startswith(window[1:]) for other in _PROPER_NOUNS)):
                    # 「在卡兹」这类：首字错配命中「萨卡兹」，但窗口后缀
                    # 「卡兹」本身是另一专名（卡兹戴尔）的前缀，实为
                    # 「在」+残词，跳过
                    continue
                if (wlen == n and window[:-1] == noun[:-1]
                        and window[-1] in "的地得了呢吧啊呀嘛噢哦。，！？；：…"):
                    # 「卡兹戴的」这类：专名词尾缺字 + 语气词，补全专名、
                    # 保留语气词（只消费 n-1 字），不当成尾字错写吃掉
                    out.append(noun)
                    i += n - 1
                    replaced = True
                    break
                if _edit_distance_le1(window, noun):
                    out.append(noun)
                    i += wlen
                    if any(ord(c) < 128 for c in noun):
                        # 替换路径同样吞掉尾部噪字串（r18 三验：原文是
                        # M0n3tre——6 字窗口 le1 换成 Mon3tr 后，尾随的
                        # e 不在窗口内，精确分支的吞字够不着它）
                        while i < len(chars) and chars[i].isascii() and chars[i].isalnum():
                            i += 1
                    else:
                        i = _swallow_residue(chars, i)
                    replaced = True
                    break
            if replaced:
                break
        if not replaced:
            out.append(chars[i])
            i += 1
    result = "".join(out)
    if result != reply:
        # 留证：判词考古多次被"输出已是修后状态"误导（Mon3tre 悬案），
        # 凡是做过替换就把原文打出来，日志里永远能追到模型裸输出
        print(f"[专名纠错] 原文: {reply}")
    return result


def _bad_reply(reply: str) -> bool:
    """体检：回复是否含有上述系统错误模式。命中则值得重采样。

    英文字母占比 >40% 也判出戏（角色回复应为中文；r3 出现过整句英文事故，
    按单词长度匹配抓不到短词组成的英文句，改用字母占比）。
    """
    if not reply:
        return False
    if _BAD_PATTERNS.search(reply):
        return True
    if _has_repetition(reply):
        return True
    letters = len(_ASCII_LETTER.findall(reply))
    return letters / len(reply) > 0.4

# 同时支持 `python src/inference.py` 与 `python -m src.inference` 两种运行方式
try:
    from src.lora import apply_lora, disable_lora, load_lora
    from src.model_utils import load_base_model, load_tokenizer
    from src.memory.memory_store import MemoryStore
    from src.memory.memory_injector import MemoryInjector
    from src.personality.persona_manager import PersonaManager, VALID_MODES
except ImportError:
    from lora import apply_lora, disable_lora, load_lora
    from model_utils import load_base_model, load_tokenizer
    from memory.memory_store import MemoryStore
    from memory.memory_injector import MemoryInjector
    from personality.persona_manager import PersonaManager, VALID_MODES

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _extract_text_lines(voice_lines) -> list:
    """把 parsed json 里的 voice_lines 统一摊平成字符串列表。

    兼容两种结构（取决于解析模块的输出）：
        - 列表：["台词1", {"text": "台词2", ...}, ...]
        - 按类别分组：{"交谈": [...], "作战中": [...], ...}
    """
    lines = []

    def _push(item):
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, dict):
            text = str(item.get("text") or item.get("line") or item.get("content") or "").strip()
        else:
            text = ""
        if text:
            lines.append(text)

    if isinstance(voice_lines, dict):
        for value in voice_lines.values():
            if isinstance(value, list):
                for item in value:
                    _push(item)
            else:
                _push(value)
    elif isinstance(voice_lines, list):
        for item in voice_lines:
            _push(item)
    return lines


class NPCManager:
    """明日方舟干员 NPC 管理器：多角色、可切换 LoRA adapter 的对话引擎。"""

    # 中文名 -> operator key（terminal_chat 的 @ 路由也用这份映射）
    OPERATORS = {
        "阿米娅": "amiya",
        "凯尔希": "kaltsit",
        "银灰": "silverash",
        "W": "w",
        "能天使": "exusiai",
    }

    def __init__(self,
                 model_name: str = "Qwen/Qwen3-1.7B",  # 与 configs 训练基座保持一致
                 data_dir="data/raw/operators",
                 ckpt_dir="checkpoints/lora",
                 lora_config: dict = None,
                 memory_dir="data/memory_indices",
                 use_memory: bool = True,
                 persona_mode: str = "blended",
                 personas_dir="data/personas",
                 load_in_4bit: bool = False,  # 4B QLoRA 支线：与训练时的量化方式一致
                 load_in_8bit: bool = False):  # 8-bit 对照实验：与训练时的量化方式一致
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.data_dir = _resolve(data_dir)
        self.ckpt_dir = _resolve(ckpt_dir)
        # LoRA 结构必须与训练时一致，否则 adapter 权重灌不进去
        self.lora_config = lora_config or {
            "r": 8, "alpha": 16, "dropout": 0.05,
            "target_modules": ("q_proj", "v_proj"),
        }
        # 记忆系统：索引目录与总开关；MemoryStore 按干员懒加载
        self.memory_dir = _resolve(memory_dir)
        self.use_memory = use_memory
        self._injectors = {}  # key -> MemoryInjector；None 表示"该干员无记忆索引"
        # 人设系统：base/enhanced/blended 三种模式，由 PersonaManager 统一组装 prompt
        if persona_mode not in VALID_MODES:
            raise ValueError(f"[推理] 未知 persona_mode={persona_mode}，可选：{VALID_MODES}")
        self.persona_mode = persona_mode
        self.persona_manager = PersonaManager(base_dir=self.data_dir, enhanced_dir=personas_dir)

        print(f"[推理] 正在初始化（device={self.device}）...")
        self.tokenizer = load_tokenizer(model_name)
        self.model = load_base_model(model_name, self.device, load_in_4bit=load_in_4bit,
                                     load_in_8bit=load_in_8bit)
        self.model.eval()  # 推理模式：关掉 dropout 等训练行为

        self._lora_applied = False   # apply_lora 是否已执行（只做一次）
        self.current_key = None      # 当前挂在模型上的 adapter 属于谁
        self._has_adapter = False    # 当前角色是否真的有 adapter

        # 读取每个干员的 parsed 数据并构造 system prompt（_load_persona 写的是
        # 基础版兜底 prompt；随后 _refresh_persona_prompts 按 persona_mode 覆盖）
        self._personas = {}      # key -> system prompt 字符串
        self._voice_lines = {}   # key -> [台词, ...]
        for cn_name, key in self.OPERATORS.items():
            self._load_persona(cn_name, key)
        self._refresh_persona_prompts()

    # ---------------- 角色资料与 system prompt ----------------

    def _load_persona(self, cn_name: str, key: str) -> None:
        """读取 data/raw/operators/{中文名}_parsed.json，构造 system prompt。
        文件缺失时用 codename 兜底并警告（仍可对话，只是没有人设）。"""
        parsed_path = self.data_dir / f"{cn_name}_parsed.json"
        if parsed_path.exists():
            with open(parsed_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            print(f"[推理] 警告：找不到 {parsed_path}，干员「{cn_name}」将使用兜底人设。"
                  f"可先运行爬虫与解析模块生成该文件。")
            data = {}

        persona = data.get("persona")
        if isinstance(persona, dict):  # 兼容 persona 为结构化 dict 的情况
            persona = "；".join(f"{k}：{v}" for k, v in persona.items())
        if not persona:
            persona = f"明日方舟干员，代号 {cn_name}（{key}）"

        mood = data.get("mood") or "平静"
        topics = data.get("topics") or []
        if isinstance(topics, (list, tuple)):
            topics = "、".join(str(t) for t in topics)
        else:
            topics = str(topics)

        # 与数据构造模块统一的 system prompt 模板：人设 + 心情 + 话题 + 扮演要求
        system_prompt = (
            f"你是《明日方舟》中的干员「{cn_name}」。\n"
            f"【人设】{persona}\n"
            f"【当前心情】{mood}\n"
            f"【擅长话题】{topics}\n"
            f"请始终保持「{cn_name}」的说话风格和性格，用第一人称与博士对话，"
            f"不要暴露你是 AI 模型。"
        )
        self._personas[key] = system_prompt
        self._voice_lines[key] = _extract_text_lines(data.get("voice_lines"))

    def _refresh_persona_prompts(self) -> None:
        """按当前 persona_mode 用 PersonaManager 重建各干员 system prompt。
        单个干员失败（文件缺失/格式异常）时保留 _load_persona 写好的基础版兜底。"""
        for cn_name, key in self.OPERATORS.items():
            try:
                prompt = self.persona_manager.build_system_prompt(cn_name, mode=self.persona_mode)
            except Exception as e:
                print(f"[人设] 警告：「{cn_name}」按 {self.persona_mode} 模式生成 prompt 失败"
                      f"（{e}），已回退到基础模板。")
                continue
            self._personas[key] = prompt

    def set_persona_mode(self, mode: str) -> None:
        """切换人设模式（base / enhanced / blended）并重建所有 system prompt。"""
        if mode not in VALID_MODES:
            raise ValueError(f"[人设] 未知模式 {mode}，可选：{VALID_MODES}")
        self.persona_mode = mode
        # 先恢复基础版，再按新模式覆盖，保证失败时也有兜底
        self._personas = {}
        for cn_name, key in self.OPERATORS.items():
            self._load_persona(cn_name, key)
        self._refresh_persona_prompts()
        print(f"[人设] 人设模式已切换为 {mode}。")

    def get_available_forms(self, operator_cn: str) -> list:
        """该干员的可用形态列表（透传 PersonaManager）。"""
        return self.persona_manager.get_available_forms(operator_cn)

    def get_persona_report(self, operator_cn: str) -> str:
        """返回该干员增强人设报告的格式化文本（供 analyze 命令展示）。
        报告文件缺失时返回引导运行 personality_analyzer 的提示。"""
        if operator_cn not in self.OPERATORS:
            raise ValueError(f"[推理] 未知干员「{operator_cn}」")
        key = self.OPERATORS[operator_cn]
        report_path = self.persona_manager.enhanced_dir / f"{key}_persona_enhanced.json"
        if not report_path.exists():
            return (f"「{operator_cn}」暂无人格分析报告。\n"
                    f"请先运行：python -m src.personality.personality_analyzer --operator {key}")
        with open(report_path, "r", encoding="utf-8") as f:
            d = json.load(f)

        p = d.get("persona", {})
        s = d.get("stats", {})
        bf = p.get("big_five", {})
        bf_cn = {"openness": "开放性", "conscientiousness": "尽责性",
                 "extraversion": "外向性", "agreeableness": "宜人性", "neuroticism": "神经质"}
        bf_txt = "  ".join(f"{bf_cn.get(k, k)} {v}" for k, v in bf.items())
        top_words = "、".join(f"{w}({c})" for w, c in (s.get("top_words") or [])[:10])
        emo = "、".join(f"{k} {v * 100:.0f}%" for k, v in (s.get("emotion_dist") or {}).items())
        addr = "、".join(f"{k}×{v['count']}" for k, v in (s.get("address_patterns") or {}).items())

        return (
            f"===== 「{operator_cn}」人格分析报告（规则统计草稿，可人工编辑）=====\n"
            f"台词总数：{d.get('dialogue_count', '?')}    形态：{'、'.join(d.get('forms') or ['-'])}\n"
            f"核心特质：{'，'.join(p.get('core_traits') or ['-'])}\n"
            f"说话风格：{p.get('speaking_style', '-')}\n"
            f"压力反应：{p.get('stress_response', '-')}\n"
            f"社交模式：{p.get('social_pattern', '-')}\n"
            f"成长轨迹：{p.get('growth_arc', '-')}\n"
            f"情感范围：{p.get('emotional_range', '-')}\n"
            f"big_five（粗略估计）：{bf_txt or '-'}\n"
            f"关键统计：平均句长 {s.get('avg_sentence_len', '?')} 字，"
            f"短句占比 {(s.get('short_ratio', 0)) * 100:.0f}%，"
            f"省略号/感叹/疑问密度 {s.get('ellipsis_density', '?')}/"
            f"{s.get('exclaim_density', '?')}/{s.get('question_density', '?')} 每千字\n"
            f"称呼模式：{addr or '-'}\n"
            f"情感分布：{emo or '-'}\n"
            f"高频词 top10：{top_words or '-'}"
        )

    # ---------------- adapter 管理 ----------------

    def _ensure_lora_structure(self) -> None:
        """保证 LoRA 结构已注入（只注入一次）。"""
        if not self._lora_applied:
            apply_lora(self.model, **self.lora_config)
            self._lora_applied = True

    def load_operator(self, key: str) -> None:
        """把当前角色切换为 key：有 adapter 就加载权重，没有就退回基座模式。"""
        if key not in self.OPERATORS.values():
            raise ValueError(f"[推理] 未知干员 key：{key}，可选：{list(self.OPERATORS.values())}")

        adapter_dir = self.ckpt_dir / key
        if adapter_dir.exists():
            self._ensure_lora_structure()
            if self.current_key != key or not self._has_adapter:
                load_lora(self.model, adapter_dir)  # 同形状直接覆盖 A/B，开销极小
            self._has_adapter = True
        else:
            # 没有 adapter：若结构上已有 LoRA，生成时用 disable_lora 退化到基座
            print(f"[推理] 警告：干员 {key} 尚未训练（{adapter_dir} 不存在），"
                  f"将使用基座模型 + system prompt 对话，人设效果有限。")
            self._has_adapter = False
        self.current_key = key

    # ---------------- 记忆系统 ----------------

    def _get_memory_injector(self, key: str):
        """懒加载某干员的 MemoryInjector（首次访问时才读索引文件）。

        索引不存在或损坏时打印一次中文警告并缓存 None（该干员之后走
        无记忆模式），绝不因记忆问题让对话崩溃。
        """
        if key in self._injectors:
            return self._injectors[key]
        try:
            store = MemoryStore.load(self.memory_dir, key)
            injector = MemoryInjector(store)
        except Exception as e:
            print(f"[记忆] 警告：干员 {key} 的记忆索引不可用（{e}），"
                  f"本次对话将不使用记忆。可先运行 `python -m src.memory.build_indices` 构建索引。")
            injector = None
        self._injectors[key] = injector
        return injector

    def set_use_memory(self, flag: bool) -> None:
        """全局开关：True 时 chat() 检索并注入记忆，False 时完全跳过。"""
        self.use_memory = bool(flag)
        print(f"[记忆] 记忆系统已{'开启' if self.use_memory else '关闭'}。")

    def list_memories(self, operator_cn: str) -> list:
        """返回某干员的全部记忆卡片列表（无索引时返回空列表），
        供 terminal_chat 的 `memory` 命令展示。"""
        if operator_cn not in self.OPERATORS:
            raise ValueError(f"[推理] 未知干员「{operator_cn}」")
        injector = self._get_memory_injector(self.OPERATORS[operator_cn])
        return list(injector.store.cards) if injector else []

    # ---------------- 对话 ----------------

    def chat(self, operator_cn: str, history: list, user_msg: str,
             use_memory: bool = None, form: str = None, persona_mode: str = None) -> str:
        """与指定干员对话。

        参数：
            operator_cn:  干员中文名（须在 OPERATORS 中）。
            history:      [{"role": "user"/"assistant", "content": ...}, ...]，
                          由调用方维护；本函数不修改它，只读。
            user_msg:     用户本轮输入。
            use_memory:   本条消息是否启用记忆检索；None 表示跟随全局开关
                          self.use_memory（terminal_chat 的 --memory/--no-memory
                          临时开关通过它传入）。
            form:         本条消息指定的形态/异格（如 "阿米娅(近卫)"）；
                          非空时在 system prompt 追加该形态说明。
            persona_mode: 本条消息的人设模式（base/enhanced/blended）；
                          None 表示跟随全局 self.persona_mode。
        返回：模型新生成的回复文本。
        """
        if operator_cn not in self.OPERATORS:
            raise ValueError(f"[推理] 未知干员「{operator_cn}」，"
                             f"可选：{list(self.OPERATORS.keys())}")
        key = self.OPERATORS[operator_cn]
        self.load_operator(key)

        # 本轮是否启用记忆：优先用调用方传入值，否则用全局开关
        memory_on = self.use_memory if use_memory is None else use_memory

        # system prompt：默认用初始化时按全局模式缓存好的版本；
        # 本条指定了 form 或临时 mode 时现场组装（失败回退缓存版）
        mode = persona_mode or self.persona_mode
        if form or mode != self.persona_mode:
            try:
                system_prompt = self.persona_manager.get_form_aware_prompt(
                    operator_cn, form=form, mode=mode)
            except Exception as e:
                print(f"[人设] 警告：form/mode 定制 prompt 失败（{e}），已回退默认 prompt。")
                system_prompt = self._personas[key]
        else:
            system_prompt = self._personas[key]

        # 记忆检索与注入：命中时把【你的记忆】段落追加到 system prompt 尾部
        if memory_on:
            injector = self._get_memory_injector(key)
            if injector is not None:
                # 先 retrieve 一次用于打印命中日志（含 score，方便调阈值），
                # build_memory_context 内部会再 retrieve 一次用于格式化——
                # bge-small 编码单句是毫秒级开销，重复一次可忽略。
                hits = injector.store.retrieve(user_msg, top_k=2)
                if hits:
                    hit_desc = "、".join(f"{h.get('event_name', '?')}(score={h['score']:.3f})" for h in hits)
                    print(f"[记忆] {key} 命中 {len(hits)} 条：{hit_desc}")
                    memory_ctx = injector.build_memory_context(user_msg)
                    if memory_ctx:
                        system_prompt = system_prompt + "\n\n" + memory_ctx

        # 组装完整对话：system + 历史 + 本轮用户消息
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_msg})

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,  # Qwen3 必须关思考，否则输出带 <think> 段污染回复
        )
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.device)

        # 推理 v5（r9 判词后）：系统错误（元叙述/AI腔/英文/注入格式泄漏）呈
        # 逐采样随机分布，用"生成→正则体检→降温重试"过滤，最多 3 次采样，
        # 直接压制随机性错误而不影响正常回复的风格多样性。
        best = None
        for attempt, temp in enumerate((0.6, 0.45, 0.3)):
            reply = self._generate_once(inputs, temperature=temp)
            if not _bad_reply(reply):
                if attempt:
                    print(f"[体检] 第 {attempt+1} 次采样通过（前 {attempt} 次命中系统错误模式）")
                return _fix_proper_nouns(reply)
            if best is None:
                best = reply  # 留一版兜底，避免极端情况下无输出
        # 迭代 2（r14 判词后）：能天使爆炸是权重级（三档温度全炸），
        # 兜底不再返回爆炸全文，而是截断到重复起点，保住前半截可读内容。
        truncated = _truncate_at_repetition(best)
        print(f"[体检] 3 次采样均命中系统错误模式，返回截断兜底（{len(best)} -> {len(truncated)} 字）")
        return _fix_proper_nouns(truncated)

    def _generate_once(self, inputs, temperature: float) -> str:
        """单次采样生成，返回解码后的新文本（不含 prompt 回显）。"""
        # 无 adapter 的角色用 disable_lora 关掉旁路，保证输出的是纯基座行为
        lora_ctx = disable_lora(self.model) if (self._lora_applied and not self._has_adapter) else nullcontext()
        with torch.no_grad(), lora_ctx:
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=True,
                # 推理参数（r8 对照实验后回调）：0.35 低温使风格题变平、
                # 干净题数无增益（18 vs 18），回调 0.6；repetition_penalty
                # 保留——r8 证实它治好了长篇重复感慨且无负面影响。
                temperature=temperature,
                top_p=0.9,
                repetition_penalty=1.1,
                # 迭代 2（r14 判词后）：能天使爆炸是权重级，体检+重采样防不住，
                # 在生成阶段加硬约束——任意 4-gram 不允许重复出现，
                # 从采样源头堵死 n-gram 循环。取 4 而非 3：中文 3-gram 偏短，
                # 「博士你」「我不是」这类自然搭配可能被误伤。
                no_repeat_ngram_size=4,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # 只解码新生成的部分（去掉 prompt 回显）
        new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()

    def proactive_message(self, operator_cn: str) -> str:
        """主动消息：从该角色的台词里随机挑一条返回（简单稳定的开场方案）。"""
        if operator_cn not in self.OPERATORS:
            raise ValueError(f"[推理] 未知干员「{operator_cn}」")
        key = self.OPERATORS[operator_cn]
        lines = self._voice_lines.get(key) or []
        if not lines:
            return f"（「{operator_cn}」的台词数据缺失，请先运行爬虫与解析模块）"
        return random.choice(lines)


if __name__ == "__main__":
    # 简单冒烟测试：初始化并尝试一轮对话
    manager = NPCManager()
    reply = manager.chat("阿米娅", [], "你好，今天感觉怎么样？")
    print(f"阿米娅：{reply}")
    print(f"主动消息：{manager.proactive_message('阿米娅')}")
