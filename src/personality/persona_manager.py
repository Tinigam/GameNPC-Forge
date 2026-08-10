# -*- coding: utf-8 -*-
"""
模块 16：人设管理器（PersonaManager）

职责：
    统一加载两类人设数据并按模式组装 system prompt：
    - base：    data/raw/operators/{中文名}_parsed.json（爬虫/解析产出的基础人设）
    - enhanced：data/personas/{key}_persona_enhanced.json（模块 15 的规则统计报告）
    - blended： enhanced 的 persona 分析字段 + base 的 voice_lines/topics/catchphrases 合并
               （推荐默认：分析结论负责"性格骨架"，基础数据负责"语言素材"）

    enhanced 文件缺失时自动降级 base 并打印中文警告，绝不崩溃。
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

OPERATORS = {
    "阿米娅": "amiya",
    "凯尔希": "kaltsit",
    "银灰": "silverash",
    "W": "w",
    "能天使": "exusiai",
}

VALID_MODES = ("base", "enhanced", "blended")


def _resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


class PersonaManager:
    """人设加载与 system prompt 组装。"""

    def __init__(self, base_dir="data/raw/operators", enhanced_dir="data/personas",
                 aliases_path="data/operator_aliases.json"):
        self.base_dir = _resolve(base_dir)
        self.enhanced_dir = _resolve(enhanced_dir)
        aliases_file = _resolve(aliases_path)
        self._aliases = {}
        if aliases_file.exists():
            with open(aliases_file, "r", encoding="utf-8") as f:
                self._aliases = json.load(f)
        # 关系事实表（r5 盲判暴露 lore 张冠李戴后新增）：作为原子事实注入 system prompt
        self._relation_facts = {}
        facts_file = self.enhanced_dir / "relation_facts.json"
        if facts_file.exists():
            with open(facts_file, "r", encoding="utf-8") as f:
                self._relation_facts = json.load(f)
        self._cache = {}  # (operator_cn, kind) -> dict，避免每次对话都读盘

    # ---------------- 数据加载 ----------------

    def _load_base(self, operator_cn: str) -> dict:
        key = (operator_cn, "base")
        if key not in self._cache:
            path = self.base_dir / f"{operator_cn}_parsed.json"
            if not path.exists():
                raise FileNotFoundError(f"[人设] 找不到基础人设文件：{path}")
            with open(path, "r", encoding="utf-8") as f:
                self._cache[key] = json.load(f)
        return self._cache[key]

    def _load_enhanced(self, operator_cn: str):
        """读 enhanced json；缺失返回 None（调用方负责降级）。"""
        key = (operator_cn, "enhanced")
        if key not in self._cache:
            op_key = OPERATORS.get(operator_cn)
            if not op_key:
                raise ValueError(f"[人设] 未知干员「{operator_cn}」")
            path = self.enhanced_dir / f"{op_key}_persona_enhanced.json"
            if not path.exists():
                self._cache[key] = None
            else:
                with open(path, "r", encoding="utf-8") as f:
                    self._cache[key] = json.load(f)
        return self._cache[key]

    def load_persona(self, operator_cn: str, mode: str = "blended") -> dict:
        """按模式加载人设数据。

        - base：     基础 parsed json 原样返回；
        - enhanced： 增强报告原样返回，缺失时降级 base 并警告；
        - blended：  {"name", "persona"(enhanced 的分析字段), "system_prompt_template",
                      "forms", "form_specific_notes",
                      "voice_lines"/"topics"/"catchphrases"(来自 base)}，
                     enhanced 缺失时降级为 base 包装。
        """
        if mode not in VALID_MODES:
            raise ValueError(f"[人设] 未知模式 {mode}，可选：{VALID_MODES}")

        if mode == "base":
            return self._load_base(operator_cn)

        enhanced = self._load_enhanced(operator_cn)
        if enhanced is None:
            print(f"[人设] 警告：「{operator_cn}」缺少增强人设（data/personas/ 下无文件），"
                  f"已降级为 base 模式。可运行 `python -m src.personality.personality_analyzer` 生成。")
            if mode == "enhanced":
                return self._load_base(operator_cn)
            base = self._load_base(operator_cn)
            return self._blend(operator_cn, None, base)

        if mode == "enhanced":
            return enhanced
        return self._blend(operator_cn, enhanced, self._load_base(operator_cn))

    @staticmethod
    def _blend(operator_cn: str, enhanced: dict, base: dict) -> dict:
        """合并 enhanced 分析字段 + base 语言素材。"""
        blended = {
            "name": operator_cn,
            "persona": (enhanced or {}).get("persona") or {},
            "system_prompt_template": (enhanced or {}).get("system_prompt_template"),
            "forms": (enhanced or {}).get("forms") or [],
            "form_specific_notes": (enhanced or {}).get("form_specific_notes") or {},
            "stats": (enhanced or {}).get("stats") or {},
        }
        for field in ("voice_lines", "topics", "catchphrases"):
            if base.get(field) is not None:
                blended[field] = base[field]
        # base 的自然语言 persona 简介也保留一份，供 prompt 兜底引用
        if base.get("persona"):
            blended["base_persona_text"] = base["persona"]
        return blended

    # ---------------- system prompt 组装 ----------------

    def build_system_prompt(self, operator_cn: str, mode: str = "blended") -> str:
        """组装 system prompt。

        blended/enhanced：原子陈述列表——编号事实条目（身份 / 性格 / 说话风格 /
                          压力反应 / 边界指令）+ "请用第一人称回复，保持角色一致性。"
        base（或 enhanced 缺失降级后）：沿用基础 persona 文本的简易模板（不变）。
        """
        data = self.load_persona(operator_cn, mode)

        if mode == "base" or "persona" not in data:
            # base 模式：data 即 parsed json
            persona = data.get("persona")
            if isinstance(persona, dict):
                persona = "；".join(f"{k}：{v}" for k, v in persona.items())
            persona = persona or f"明日方舟干员「{operator_cn}」"
            mood = data.get("mood") or "平静"
            return (f"你是《明日方舟》中的干员「{operator_cn}」。\n"
                    f"【人设】{persona}\n"
                    f"【当前心情】{mood}\n"
                    f"请始终保持「{operator_cn}」的说话风格和性格，用第一人称与博士对话，"
                    f"不要暴露你是 AI 模型。")

        p = data.get("persona") or {}
        if not p.get("core_traits"):
            # blended 但 enhanced 缺失降级：_blend 产物的 persona 为空，退回 base 模板
            return self.build_system_prompt(operator_cn, mode="base")

        # 原子陈述列表（PRP Faithfulness 结论：一条一事实比一整段话
        # 更利于小模型全局遵守）。条目数随字段内容在 5-8 条之间浮动：
        #   1 身份 + 2..N 性格特质（每条一个 trait）+ 说话风格 + 压力反应 + 边界指令
        traits = [str(t).rstrip("。") for t in p["core_traits"] if t]
        style = (p.get("speaking_style") or "自然").rstrip("。")
        stress = (p.get("stress_response") or "保持冷静").rstrip("。")
        # base 的自然语言 persona 简介作为"身份"条目的素材（blend 时保留过）
        identity = (data.get("base_persona_text") or f"明日方舟干员「{operator_cn}」"
                    ).rstrip("。")

        facts = [f"身份：{identity}。"]
        facts.append("性格：" + "；".join(traits) + "。")
        facts.append(f"说话风格：{style}。")
        facts.append(f"面对压力时：{stress}。")
        # 边界指令：配合数据侧的边界负样本，要求模型对不知道的事坦然否认。
        # r4 盲判发现「不知道的事会说不记得」覆盖不到"别人经历张冠李戴"场景
        # （模型会把其他干员的事迹当成自己的顺着聊），补一条显式否认指令。
        facts.append("你不知道的事会坦然说不记得，绝不编造。")
        # 边界指令（v3 措辞）：r5/r6 发现旧措辞「不属于你的经历要明确否认」
        # 过度触发——模型把真实记忆（霜星）、自己的同事（可露希尔/华法琳）、
        # 甚至自己的本职（凯尔希被问诊）也一并否认。改为显式划定触发范围：
        # 只对"明显属于别人的事迹"澄清，真实记忆与关系必须自然承认。
        facts.append("博士有时会把你和其他干员搞混：只有当他说的经历明显属于别人"
                     "（你没做过的事，如送快递、当雇佣兵、主刀手术）时，才澄清"
                     "「那不是我的经历」；你自己的真实记忆和身边的人，要自然地承认和讲述。")
        # 关系事实注入（r5 暴露 lore 张冠李戴：维什戴尔取名/恩雅关系/霜星身份等）。
        # 一条一事实的短句列表合并为一行，口径与训练数据 LORE_RELATION_FACTS 一致。
        relations = self._relation_facts.get(operator_cn) or []
        if relations:
            facts.append("重要的人和事实：" + "；".join(str(r).rstrip("。") for r in relations) + "。")

        lines = "\n".join(f"{i}. {fact}" for i, fact in enumerate(facts, start=1))
        return (f"你是{operator_cn}。以下是你必须遵守的事实：\n"
                f"{lines}\n"
                f"请用第一人称回复，保持角色一致性。")

    # ---------------- 形态（form/异格） ----------------

    def get_available_forms(self, operator_cn: str) -> list:
        """返回该干员的可用形态列表：优先 enhanced json 的 forms（真实台词分布），
        缺失时从别名表反查。"""
        enhanced = self._load_enhanced(operator_cn)
        if enhanced and enhanced.get("forms"):
            return list(enhanced["forms"])
        return list(self._aliases.get(operator_cn, [operator_cn]))

    def get_form_aware_prompt(self, operator_cn: str, form: str = None, mode: str = "blended") -> str:
        """在 build_system_prompt 基础上，指定 form 时追加该形态的说明
        （来自 enhanced 的 form_specific_notes；找不到就忽略并警告）。"""
        prompt = self.build_system_prompt(operator_cn, mode)
        if not form:
            return prompt
        notes = (self.load_persona(operator_cn, mode).get("form_specific_notes")
                 if mode != "base" else None)
        if notes and form in notes:
            return prompt + f"\n【形态设定】你当前以「{form}」的身份出场。{notes[form]}"
        print(f"[人设] 警告：找不到「{operator_cn}」形态「{form}」的说明，已忽略 form 设定。")
        return prompt


if __name__ == "__main__":
    # ==================== 自测：三种模式 + form 感知（依赖真实数据文件） ====================
    pm = PersonaManager()

    for mode in VALID_MODES:
        prompt = pm.build_system_prompt("阿米娅", mode)
        assert prompt and "阿米娅" in prompt
        print(f"---- {mode} ----\n{prompt}\n")

    # enhanced 存在时 blended 应含 core_traits 内容
    if (PROJECT_ROOT / "data/personas/amiya_persona_enhanced.json").exists():
        blended = pm.load_persona("阿米娅", "blended")
        assert blended["persona"].get("core_traits"), "blended 应含 enhanced 的 core_traits"
        assert "voice_lines" in blended, "blended 应含 base 的 voice_lines"
        forms = pm.get_available_forms("阿米娅")
        assert forms, "forms 不应为空"
        p2 = pm.get_form_aware_prompt("阿米娅", form=forms[0])
        assert "形态设定" in p2
        # 不存在的 form：忽略并警告，prompt 不变
        p3 = pm.get_form_aware_prompt("阿米娅", form="不存在的形态")
        assert "形态设定" not in p3

    print("[自测] persona_manager.py 全部断言通过。")
