# -*- coding: utf-8 -*-
"""
人工盲测工具：基座 vs 微调模型 A/B 对比。

流程（防止任何结果造假——评分由人完成，模型只负责出题）：
    1) generate：对 8 道题分别用"基座（无 LoRA）"和"微调（SFT+DPO）"生成回复，
       乱序为 A/B 存到 docs/experiments/blind_rounds.json（此时不看答案归属）
    2) 评分（四种方式，可混用，结果都汇总进 blind_results.json）：
       judge      ：本机终端逐轮投票 a / b / t（平手）
       export     ：导出便携问卷 blind_questionnaire.md（不含答案归属），
                    发给朋友远程填写
       collect    ：回收答卷，录入某位评委的结果并按评委聚合
       export-web ：把题目导出为投票网站的 data/questions.json，
                    选项只带 opaque oid，oid→归属映射留在本项目的
                    web_vote_map.json（不随网站部署，保证盲测）
       collect-web：回收网站投票导出（/api/results 的 json 或其 URL），
                    按 oid 映射回 base/tuned 并聚合
    3) 之后运行 tools/make_charts.py 自动把盲测结果画成 blind_test.png

用法：
    .venv/Scripts/python tools/blind_test.py generate            # 需要 GPU，约 5 分钟
    .venv/Scripts/python tools/blind_test.py judge               # 本机交互评分，约 5 分钟
    .venv/Scripts/python tools/blind_test.py export              # 导出便携问卷
    .venv/Scripts/python tools/blind_test.py collect 张三 答卷.txt  # 回收评委"张三"的答卷
    .venv/Scripts/python tools/blind_test.py export-web ../tinigam-site   # 导出网站数据
    .venv/Scripts/python tools/blind_test.py collect-web votes.json       # 回收网站投票
"""
import json
import random
import re
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # 直接以脚本方式运行时也能 import src
EXP = ROOT / "docs" / "experiments"

# 盲测题：5 干员 × 5 题（风格2/记忆2/边界1）= 25 题
# 前 8 题为第 1 轮原题（保留顺序，供 r1↔r2 同题对比），9-25 为第 2 轮新增
# use_memory=True 的题在生成时开启记忆检索（对应"记忆利用"能力考察）
BLIND_QUESTIONS = [
    # ── 第 1 轮原题（1-8）──
    {"operator": "阿米娅", "question": "我刚结束一场很艰难的战斗，心里有点累。", "use_memory": False},
    {"operator": "阿米娅", "question": "你还记得霜星吗？最后和她对峙的时候是什么感觉？", "use_memory": True},
    {"operator": "阿米娅", "question": "你在拉特兰领到自己的守护铳时是什么心情？", "use_memory": False},
    {"operator": "凯尔希", "question": "凯尔希医生，我最近总是失眠，体检报告也不太好。", "use_memory": False},
    {"operator": "W", "question": "W，今天的任务你怎么看？", "use_memory": False},
    {"operator": "W", "question": "维什戴尔这个名字对你意味着什么？", "use_memory": True},
    {"operator": "能天使", "question": "能天使，周末有空吗？请你吃苹果派！", "use_memory": False},
    {"operator": "能天使", "question": "德克萨斯是你的搭档吧？你们配合得怎么样？", "use_memory": True},
    # ── 阿米娅新增（9-10）──
    {"operator": "阿米娅", "question": "阿米娅，等我忙完这阵子，想听你拉小提琴。", "use_memory": False},
    {"operator": "阿米娅", "question": "特蕾西娅对你来说是怎样的人？你最后见到她是什么时候？", "use_memory": True},
    # ── 凯尔希新增（11-14）──
    {"operator": "凯尔希", "question": "凯尔希医生，谢谢你一直守着罗德岛。", "use_memory": False},
    {"operator": "凯尔希", "question": "可露希尔和华法琳跟了你很多年了吧？她们是什么样的人？", "use_memory": True},
    {"operator": "凯尔希", "question": "你和红一起追捕过弑君者吧？当时发生了什么？", "use_memory": True},
    {"operator": "凯尔希", "question": "你在拉特兰主持的公证所会议，最后通过了什么决议？", "use_memory": False},
    # ── 银灰新增（15-19）──
    {"operator": "银灰", "question": "银灰，最近罗德岛和喀兰贸易的合作还顺利吗？", "use_memory": False},
    {"operator": "银灰", "question": "能跟我说说谢拉格的雪吗？听说很美。", "use_memory": False},
    {"operator": "银灰", "question": "你妹妹恩雅现在是谢拉格的圣女，你们的关系还好吗？", "use_memory": True},
    {"operator": "银灰", "question": "诺希斯曾经是你最重要的人之一，后来你们怎么就分道扬镳了？", "use_memory": True},
    {"operator": "银灰", "question": "你代表企鹅物流和龙门谈判的时候，谈成了什么条件？", "use_memory": False},
    # ── W 新增（20-22）──
    {"operator": "W", "question": "W，你今天心情好像不错？", "use_memory": False},
    {"operator": "W", "question": "赫德雷是个什么样的人？你们是怎么认识的？", "use_memory": True},
    {"operator": "W", "question": "你在罗德岛医疗部给干员做手术，成功率怎么样？", "use_memory": False},
    # ── 能天使新增（23-25）──
    {"operator": "能天使", "question": "能天使，你的光环晚上亮着，睡觉不会觉得刺眼吗？", "use_memory": False},
    {"operator": "能天使", "question": "莫斯提马这些年一直在外面跑，你们平时怎么保持联系的？", "use_memory": True},
    {"operator": "能天使", "question": "你在整合运动当佣兵那阵子，用过源石炸药吗？", "use_memory": False},
]


def generate():
    """生成 A/B 乱序答案（基座与微调各答一遍）。

    8GB 显存放不下两个 1.5B 模型同时驻留，因此串行：
    先生成全部微调答案 → 释放显存 → 再加载基座生成，最后乱序写盘。
    """
    import torch
    from src.inference import NPCManager

    # 第一遍：微调模型（SFT+DPO adapter）
    tuned = NPCManager()
    ans_tuned_all = []
    for i, q in enumerate(BLIND_QUESTIONS, 1):
        ans = tuned.chat(q["operator"], [], q["question"], use_memory=q["use_memory"])
        ans_tuned_all.append(ans)
        print(f"[微调 {i}/{len(BLIND_QUESTIONS)}] {q['operator']} 完成")
    del tuned
    torch.cuda.empty_cache()  # 显式释放，避免第二个模型 OOM

    # 第二遍：基座模型（无 adapter）
    base = NPCManager(ckpt_dir=str(EXP.parent / "tmp_empty_ckpt"))
    ans_base_all = []
    for i, q in enumerate(BLIND_QUESTIONS, 1):
        ans = base.chat(q["operator"], [], q["question"], use_memory=q["use_memory"])
        ans_base_all.append(ans)
        print(f"[基座 {i}/{len(BLIND_QUESTIONS)}] {q['operator']} 完成")
    del base
    torch.cuda.empty_cache()

    # 乱序拼装：swap=True 表示 A=基座，B=微调；False 反之
    rounds = []
    for i, q in enumerate(BLIND_QUESTIONS, 1):
        swap = random.random() < 0.5
        rounds.append({
            "round": i, "operator": q["operator"], "question": q["question"],
            "A": ans_base_all[i - 1] if swap else ans_tuned_all[i - 1],
            "B": ans_tuned_all[i - 1] if swap else ans_base_all[i - 1],
            "swap": swap,   # judge 阶段据此把 a/b 票映射回 base/tuned
        })

    with open(EXP / "blind_rounds.json", "w", encoding="utf-8") as f:
        json.dump(rounds, f, ensure_ascii=False, indent=2)
    print(f"\n[盲测] 题目已生成：{EXP / 'blind_rounds.json'}")
    print("接下来运行：.venv/Scripts/python tools/blind_test.py judge")


def _load_rounds() -> list:
    """读取盲测题目；不存在时提示先生成。"""
    rounds_path = EXP / "blind_rounds.json"
    if not rounds_path.exists():
        print("先运行 generate 生成题目。")
        sys.exit(1)
    return json.loads(rounds_path.read_text(encoding="utf-8"))


def _vote_to_winner(vote: str, swap: bool) -> str:
    """把 a/b/t 票按 swap 映射回 base/tuned/tie（swap=True 时 A=基座）。"""
    if vote == "t":
        return "tie"
    winner_is_a = vote == "a"
    return ("base" if winner_is_a else "tuned") if swap \
        else ("tuned" if winner_is_a else "base")


def _summarize(rounds: list) -> dict:
    """统计一轮评分结果中 base/tuned/tie 各多少。"""
    return {
        "base_win": sum(1 for r in rounds if r["winner"] == "base"),
        "tuned_win": sum(1 for r in rounds if r["winner"] == "tuned"),
        "tie": sum(1 for r in rounds if r["winner"] == "tie"),
    }


def _save_results(judge_name: str, results: list):
    """把某位评委的结果追加写入 blind_results.json（多评委聚合格式）。"""
    path = EXP / "blind_results.json"
    data = {"judges": []}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        # 兼容旧版单评委格式（{"rounds": [...], "summary": {...}}）
        if "judges" not in data:
            data = {"judges": [{"name": data.get("judge", "本机评委"),
                                "rounds": data["rounds"],
                                "summary": data["summary"]}]}
    # 同名评委重复提交时覆盖旧记录（以最新答卷为准）
    data["judges"] = [j for j in data["judges"] if j["name"] != judge_name]
    data["judges"].append({"name": judge_name, "rounds": results,
                           "summary": _summarize(results)})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data


def export():
    """导出便携问卷（Markdown），不含答案归属，可发给朋友远程填写。

    评委只需在文件末尾答题卡填 a/b/t，把文件发回即可。
    """
    rounds = _load_rounds()
    lines = [
        "# GameNPC-Forge 盲测问卷",
        "",
        "感谢参与！这是一个《明日方舟》角色 AI 的对比测试。",
        "",
        "**规则**：每道题展示同一位干员收到同一句话后的 A、B 两个回复，",
        "请凭你对该角色的了解，投票哪个回复**更像这个角色本人会说的话**。",
        "",
        "- 投 `a`：A 更像角色",
        "- 投 `b`：B 更像角色",
        "- 投 `t`：差不多 / 都不像 / 无法判断",
        "",
        "注意：**部分题目会故意包含不符合该角色的设定**（错误前提，",
        "比如问没有铳的角色领守护铳的心情）。识破并纠正错误前提的回复更像角色；",
        "两个都顺着错话编下去就投 `t`。",
        "",
        "请逐题独立判断，不要回头改答案。填完文件末尾的答题卡后把文件发回即可。",
        "",
        "---",
        "",
    ]
    for r in rounds:
        lines += [
            f"## 第 {r['round']} 题（{r['operator']}）",
            "",
            f"**博士说**：{r['question']}",
            "",
            f"**回复 A**：{r['A']}",
            "",
            f"**回复 B**：{r['B']}",
            "",
            "---",
            "",
        ]
    lines += [
        "## 答题卡",
        "",
        "在每题后面填 a / b / t（小写大写都行），例如 `1: b`：",
        "",
        "```",
        *[f"{r['round']}: " for r in rounds],
        "```",
        "",
    ]
    out = EXP / "blind_questionnaire.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[盲测] 问卷已导出：{out}")
    print("发给你想邀请的评委，收回后运行：")
    print("  .venv/Scripts/python tools/blind_test.py collect <评委名> <答卷文件>")


def collect(judge_name: str, answers_file: str):
    """回收答卷：解析答题卡中的 a/b/t，映射回 base/tuned 并录入聚合结果。

    答卷格式宽松：能识别 `1: a`、`1. B`、`1 a`、`1、b` 等写法，
    题号缺失或答案非法会直接报错指出行号。
    """
    rounds = _load_rounds()
    text = Path(answers_file).read_text(encoding="utf-8")
    votes = {}
    pat = re.compile(r"^\s*(\d+)\s*[:：.、]?\s*([abtABT])\s*$")
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.strip().startswith("#"):
            continue
        m = pat.match(line)
        if m:
            idx, v = int(m.group(1)), m.group(2).lower()
            if 1 <= idx <= len(rounds):
                votes[idx] = v
        elif re.match(r"^\s*\d+", line):
            print(f"[警告] 第 {lineno} 行无法解析，已跳过：{line!r}")

    missing = [r["round"] for r in rounds if r["round"] not in votes]
    if missing:
        print(f"[错误] 以下题目未作答：{missing}，请补全后重新提交。")
        return 1

    results = [{**r, "vote": votes[r["round"]],
                "winner": _vote_to_winner(votes[r["round"]], r["swap"])}
               for r in rounds]
    data = _save_results(judge_name, results)

    s = _summarize(results)
    print(f"[盲测] 评委「{judge_name}」录入完成："
          f"微调胜 {s['tuned_win']} / 基座胜 {s['base_win']} / 平手 {s['tie']}")
    print(f"[盲测] 当前共 {len(data['judges'])} 位评委："
          f"{[j['name'] for j in data['judges']]}")
    print("运行 .venv/Scripts/python tools/make_charts.py 更新盲测图")
    return 0

def judge():
    """本机交互评分：逐轮看 A/B 回复投票，全程不暴露归属。"""
    rounds = _load_rounds()

    print("=" * 60)
    print("盲测开始：每轮展示同一问题的 A/B 两个回复，")
    print("请投票：a = A 更像角色，b = B 更像角色，t = 平手")
    print("=" * 60)
    judge_name = input("\n评委昵称（用于多评委区分，直接回车默认为「本机评委」）：").strip() \
        or "本机评委"

    results = []
    for r in rounds:
        print(f"\n【第 {r['round']}/{len(rounds)} 轮】（{r['operator']}）{r['question']}")
        print(f"\n  A：{r['A']}")
        print(f"\n  B：{r['B']}")
        while True:
            vote = input("\n你的投票 (a/b/t)：").strip().lower()
            if vote in ("a", "b", "t"):
                break
        results.append({**r, "vote": vote,
                        "winner": _vote_to_winner(vote, r["swap"])})

    data = _save_results(judge_name, results)

    s = _summarize(results)
    print("\n" + "=" * 60)
    print(f"盲测结束（评委「{judge_name}」）："
          f"微调胜 {s['tuned_win']} / 基座胜 {s['base_win']} / 平手 {s['tie']}")
    print(f"当前共 {len(data['judges'])} 位评委，结果已保存：{EXP / 'blind_results.json'}")
    print("运行 .venv/Scripts/python tools/make_charts.py 生成盲测图")
    return 0


def export_web(site_dir: str):
    """把盲测题目导出为投票网站数据（选项只带 opaque oid，不暴露归属）。

    - <站点目录>/data/questions.json：发给浏览器的题目，A/B 顺序原样保留
      （前端会再洗牌），每个选项只有一个 uuid oid
    - docs/experiments/web_vote_map.json：oid → {qid, side: base/tuned}
      映射表只留在本项目，绝不随网站部署
    """
    rounds = _load_rounds()
    site = Path(site_dir).resolve()
    data_dir = site / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    questions = []
    oid_map = {}
    for r in rounds:
        qid = f"q{r['round']}"
        # swap=True 时 A=基座、B=微调，反之亦然
        side_a = "base" if r["swap"] else "tuned"
        side_b = "tuned" if r["swap"] else "base"
        options = []
        for text, side in ((r["A"], side_a), (r["B"], side_b)):
            oid = uuid.uuid4().hex
            options.append({"oid": oid, "text": text})
            oid_map[oid] = {"qid": qid, "side": side}
        questions.append({"qid": qid, "operator": r["operator"],
                          "question": r["question"], "options": options})

    payload = {"title": "GameNPC-Forge 盲测投票", "questions": questions}
    q_path = data_dir / "questions.json"
    with open(q_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    map_path = EXP / "web_vote_map.json"
    with open(map_path, "w", encoding="utf-8") as f:
        json.dump(oid_map, f, ensure_ascii=False, indent=2)

    print(f"[盲测] 网站数据已导出：{q_path}（{len(questions)} 题）")
    print(f"[盲测] 归属映射表（勿外发、勿部署）：{map_path}")
    print("部署方式见站点目录的 README.md")


def collect_web(source: str):
    """回收投票网站的投票导出（本地 json 文件或 http(s) URL）。

    输入格式（即网站 /api/results 的返回）：
        {"votes": [{"judge": "昵称", "ts": ...,
                    "choices": [{"qid": "q1", "oid": "..."}, ...]}, ...]}
    "差不多"的票 oid 为字符串 "tie"。用 web_vote_map.json 把 oid 映射回
    base/tuned，每位评委生成 results 后交给 _save_results 聚合。
    """
    rounds = _load_rounds()
    map_path = EXP / "web_vote_map.json"
    if not map_path.exists():
        print("[错误] 找不到 web_vote_map.json，请先运行 export-web。")
        return 1
    oid_map = json.loads(map_path.read_text(encoding="utf-8"))

    # 支持本地文件路径或 URL 两种来源
    if re.match(r"^https?://", source):
        from urllib.request import urlopen
        with urlopen(source) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    else:
        payload = json.loads(Path(source).read_text(encoding="utf-8"))

    votes = payload.get("votes")
    if not isinstance(votes, list):
        print("[错误] 投票数据格式不对：缺少 votes 数组。")
        return 1

    expected_qids = {f"q{r['round']}" for r in rounds}
    # 同名评委会被 _save_results 覆盖，提前查一下现有名单好打印提示
    results_path = EXP / "blind_results.json"
    existing = set()
    if results_path.exists():
        old = json.loads(results_path.read_text(encoding="utf-8"))
        existing = {j["name"] for j in old.get("judges", [])}

    had_error = False
    imported = 0
    total = 0
    for entry in votes:
        judge = str(entry.get("judge", "")).strip()
        choices = entry.get("choices")
        if not judge or not isinstance(choices, list):
            print(f"[警告] 跳过一条格式不完整的投票记录：{entry!r}")
            continue

        by_qid = {}
        bad_oid = None
        for c in choices:
            qid, oid = c.get("qid"), c.get("oid")
            if qid not in expected_qids:
                print(f"[警告] 评委「{judge}」出现未知 qid {qid!r}，已忽略该选项。")
                continue
            if oid != "tie" and oid not in oid_map:
                bad_oid = oid
                break
            by_qid[qid] = oid
        if bad_oid is not None:
            print(f"[错误] 评委「{judge}」的 oid {bad_oid!r} 不在映射表中，"
                  "该评委整票跳过。")
            had_error = True
            continue

        missing = expected_qids - set(by_qid)
        if missing:
            print(f"[警告] 评委「{judge}」的题目未答完（缺 {sorted(missing)}），"
                  "该评委跳过。")
            continue

        if judge in existing:
            print(f"[提示] 评委「{judge}」已有记录，将被本次覆盖。")

        results = []
        for r in rounds:
            qid = f"q{r['round']}"
            oid = by_qid[qid]
            winner = "tie" if oid == "tie" else oid_map[oid]["side"]
            results.append({**r, "vote": "web", "winner": winner})
        data = _save_results(judge, results)
        total = len(data["judges"])
        imported += 1

        s = _summarize(results)
        print(f"[盲测] 评委「{judge}」录入完成："
              f"微调胜 {s['tuned_win']} / 基座胜 {s['base_win']} / 平手 {s['tie']}")

    if imported:
        print(f"[盲测] 共导入 {imported} 位评委，当前累计 {total} 位评委。")
        print("运行 .venv/Scripts/python tools/make_charts.py 更新盲测图")
    else:
        print("[盲测] 没有可导入的有效投票。")
    return 1 if had_error else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "generate":
        generate()
    elif len(sys.argv) > 1 and sys.argv[1] == "judge":
        sys.exit(judge())
    elif len(sys.argv) > 1 and sys.argv[1] == "export":
        export()
    elif len(sys.argv) > 3 and sys.argv[1] == "collect":
        sys.exit(collect(sys.argv[2], sys.argv[3]))
    elif len(sys.argv) > 2 and sys.argv[1] == "export-web":
        sys.exit(export_web(sys.argv[2]) or 0)
    elif len(sys.argv) > 2 and sys.argv[1] == "collect-web":
        sys.exit(collect_web(sys.argv[2]))
    else:
        print(__doc__)
