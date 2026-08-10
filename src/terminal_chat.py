# -*- coding: utf-8 -*-
"""
模块 7：终端交互 Demo

命令：
    @干员名 消息   与指定干员对话（如 `@阿米娅 你好`，大小写/前后空格容错，
                   也接受英文 key：`@amiya 你好`）
    @干员名 --no-memory 消息    本条消息临时关闭记忆检索
    @干员名 --memory 消息       本条消息显式开启记忆检索（默认即开启）
    @干员名 --persona 模式 消息 本条用指定人设模式：base / enhanced / blended（默认 blended）
    @干员名 --form 形态 消息    本条以指定形态出场（如 --form 近卫，支持片段匹配）
    memory 干员名    列出该干员的全部记忆卡片（如 `memory 阿米娅`）
    analyze 干员名   查看该干员的人格分析报告（如 `analyze 阿米娅`）
    random         随机一位干员主动发来一条消息
    list           列出可选干员
    clear          清空"当前对话角色"的上下文（每个角色的历史相互独立）
    quit           退出

运行：
    python src/terminal_chat.py
"""

import random
import sys

# 同时支持 `python src/terminal_chat.py` 与 `python -m src.terminal_chat` 两种运行方式
try:
    from src.inference import NPCManager
    from src.personality.persona_manager import VALID_MODES
except ImportError:
    from inference import NPCManager
    from personality.persona_manager import VALID_MODES

BANNER = r"""
============================================================
  GameNPC-Forge · 明日方舟干员 AI 对话 Demo
------------------------------------------------------------
  命令：
    @干员名 消息   和干员聊天（例：@阿米娅 你好）
                   可叠加标记：--memory / --no-memory（记忆开关）
                              --persona base|enhanced|blended（人设模式）
                              --form 形态名（如 --form 近卫）
    memory 干员名  查看该干员的记忆卡片（例：memory 阿米娅）
    analyze 干员名 查看该干员的人格分析报告（例：analyze W）
    random         随机一位干员主动发消息
    list           查看可选干员
    clear          清空当前角色的对话上下文
    quit           退出
============================================================
"""


def normalize_name(raw: str, operators: dict) -> str:
    """把用户输入的干员名规范化为中文名。

    容错规则：
        - 去掉首尾空白；
        - 中文名精确匹配；
        - 大小写不敏感地匹配中文名（主要为了 W/w）和英文 key（amiya 等）。
    找不到时返回 None。
    """
    name = raw.strip()
    if name in operators:
        return name
    lowered = name.lower()
    for cn_name, key in operators.items():
        if cn_name.lower() == lowered or key.lower() == lowered:
            return cn_name
    return None


def parse_message_flags(words: list):
    """解析消息开头的标记，返回 (剩余消息词列表, options dict, 错误信息)。

    支持：
        --memory / --no-memory      本条记忆开关
        --persona base|enhanced|blended   本条人设模式
        --form 形态名                本条指定形态（值取一个 token）
    同类标记给多个时最后一个生效；带参标记缺参数/参数非法时返回错误信息。
    """
    opts = {"use_memory": None, "persona_mode": None, "form": None}
    while words:
        w = words[0]
        if w in ("--memory", "--no-memory"):
            opts["use_memory"] = (w == "--memory")
            words.pop(0)
        elif w == "--persona":
            words.pop(0)
            if not words or words[0].lower() not in VALID_MODES:
                return words, opts, f"--persona 需要参数：{' / '.join(VALID_MODES)}"
            opts["persona_mode"] = words.pop(0).lower()
        elif w == "--form":
            words.pop(0)
            if not words or words[0].startswith("--"):
                return words, opts, "--form 需要形态名参数（如 --form 近卫）"
            opts["form"] = words.pop(0)
        else:
            break
    return words, opts, None


def resolve_form(manager, operator_cn: str, raw: str):
    """把用户输入的形态名模糊匹配到真实形态：精确 > 片段包含（如"近卫"匹配"阿米娅(近卫)"）。
    匹配失败返回 None。"""
    forms = manager.get_available_forms(operator_cn)
    for f in forms:
        if f == raw:
            return f
    for f in forms:
        if raw in f:
            return f
    return None


def main():
    print(BANNER)

    # 初始化 NPCManager：首次运行需要下载模型，失败时给出中文指引
    try:
        manager = NPCManager()
    except Exception as e:
        print(f"[启动失败] NPCManager 初始化出错：{e}\n"
              f"排查建议：\n"
              f"  1. 首次运行需联网从 HuggingFace 下载 Qwen/Qwen3-1.7B"
              f"（约 3.4GB），请确认网络可用；\n"
              f"  2. 确认已在虚拟环境中安装依赖：pip install -r requirements.txt；\n"
              f"  3. 若显存不足，请关闭其他占用显卡的程序后重试。")
        return 1

    # 每个角色独立的对话历史，切换角色不串上下文
    histories = {cn: [] for cn in NPCManager.OPERATORS}
    current = None  # 当前对话角色（中文名），仅用于 clear 提示

    print("就绪。输入 list 查看干员，@干员名 消息 开始聊天。\n")

    while True:
        try:
            user_input = input("博士 > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n再见，博士。")
            break

        if not user_input:
            continue

        cmd = user_input.lower()

        # ---------- 退出 ----------
        if cmd in ("quit", "exit"):
            print("再见，博士。")
            break

        # ---------- 干员列表 ----------
        elif cmd == "list":
            print("可选干员：")
            for cn_name, key in NPCManager.OPERATORS.items():
                marker = "（当前）" if cn_name == current else ""
                print(f"  - {cn_name}（{key}）{marker}")

        # ---------- 随机主动消息 ----------
        elif cmd == "random":
            cn_name = random.choice(list(NPCManager.OPERATORS.keys()))
            msg = manager.proactive_message(cn_name)
            print(f"{cn_name}（主动）：{msg}")

        # ---------- 清空当前角色上下文 ----------
        elif cmd == "clear":
            if current is None:
                print("当前没有正在对话的角色，无需清空。")
            else:
                histories[current] = []
                print(f"已清空与「{current}」的对话上下文。")

        # ---------- 查看干员记忆卡片 ----------
        elif cmd == "memory" or cmd.startswith("memory "):
            parts = user_input.split(None, 1)
            if len(parts) < 2 or not parts[1].strip():
                print("格式：memory 干员名（例：memory 阿米娅）")
                continue
            cn_name = normalize_name(parts[1], NPCManager.OPERATORS)
            if cn_name is None:
                print(f"不认识干员「{parts[1].strip()}」。输入 list 查看可选干员。")
                continue
            cards = manager.list_memories(cn_name)
            if not cards:
                print(f"「{cn_name}」暂无记忆索引。可先运行 "
                      f"python -m src.memory.build_indices 构建。")
            else:
                print(f"「{cn_name}」的记忆卡片（共 {len(cards)} 条）：")
                for i, card in enumerate(cards, start=1):
                    summary = (card.get("memory_summary") or "").strip()
                    if len(summary) > 40:  # 一行摘要，超长截断
                        summary = summary[:40] + "……"
                    print(f"  {i}. {card.get('event_name', '（未命名事件）')}：{summary}")

        # ---------- 查看人格分析报告 ----------
        elif cmd == "analyze" or cmd.startswith("analyze "):
            parts = user_input.split(None, 1)
            if len(parts) < 2 or not parts[1].strip():
                print("格式：analyze 干员名（例：analyze 阿米娅）")
                continue
            cn_name = normalize_name(parts[1], NPCManager.OPERATORS)
            if cn_name is None:
                print(f"不认识干员「{parts[1].strip()}」。输入 list 查看可选干员。")
                continue
            print(manager.get_persona_report(cn_name))

        # ---------- @干员名 消息 ----------
        elif user_input.lstrip().startswith("@"):
            body = user_input.lstrip()[1:].strip()
            # 按第一个空白把 "@名字 消息" 切成两段
            parts = body.split(None, 1)
            if not parts or not parts[0]:
                print("格式：@干员名 消息（例：@阿米娅 你好）")
                continue
            cn_name = normalize_name(parts[0], NPCManager.OPERATORS)
            if cn_name is None:
                print(f"不认识干员「{parts[0]}」。输入 list 查看可选干员。")
                continue
            if len(parts) < 2 or not parts[1].strip():
                print(f"想对「{cn_name}」说什么呢？格式：@{cn_name} 消息")
                continue

            # 解析消息开头的标记：--memory/--no-memory、--persona 模式、--form 形态，
            # 全部只对这一条消息生效
            words, opts, err = parse_message_flags(parts[1].strip().split())
            if err:
                print(f"标记解析失败：{err}")
                continue
            message = " ".join(words).strip()
            if not message:
                print(f"想对「{cn_name}」说什么呢？格式：@{cn_name} 消息")
                continue

            # --form 片段匹配到真实形态（如"近卫" -> "阿米娅(近卫)"）
            if opts["form"]:
                matched = resolve_form(manager, cn_name, opts["form"])
                if matched is None:
                    forms = manager.get_available_forms(cn_name)
                    print(f"「{cn_name}」没有形态「{opts['form']}」，可用：{'、'.join(forms)}")
                    continue
                opts["form"] = matched

            current = cn_name
            history = histories[cn_name]
            try:
                reply = manager.chat(cn_name, history, message,
                                     use_memory=opts["use_memory"],
                                     form=opts["form"],
                                     persona_mode=opts["persona_mode"])
            except Exception as e:
                print(f"[出错了] 生成回复失败：{e}")
                continue
            # 把这一轮对话追加到该角色自己的历史里
            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": reply})
            print(f"{cn_name}：{reply}")

        # ---------- 未识别命令 ----------
        else:
            print("无法识别的输入。可用命令：@干员名 消息（可加 --memory/--no-memory"
                  " --persona 模式 --form 形态） / memory / analyze / random / list / clear / quit")

    return 0


if __name__ == "__main__":
    sys.exit(main())
