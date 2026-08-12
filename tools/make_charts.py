# -*- coding: utf-8 -*-
"""
实验图表生成：解析训练日志与评测结果，产出 README Experiments 章节所需的全部 PNG。

输入（均在 docs/experiments/ 下）：
    logs/sft.log             SFT 训练日志（含 "epoch N 结束，val_loss=X"）
    logs/dpo.log             DPO 训练日志（含 "epoch N 结束，loss=X，reward_margin=Y"）
    results_base.json        基座（无 LoRA）评测结果
    results_sft.json         SFT 评测结果
    results_sft_dpo.json     SFT+DPO 评测结果
    blind_results.json       （可选）人工盲测结果，存在时才出盲测图

输出：docs/experiments/*.png

用法：.venv/Scripts/python tools/make_charts.py
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无显示环境也能出图
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "docs" / "experiments"

# 中文字体（Windows 自带微软雅黑；缺失时回退黑体）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OPERATORS = ["amiya", "kaltsit", "silverash", "w", "exusiai"]
OP_CN = {"amiya": "阿米娅", "kaltsit": "凯尔希", "silverash": "银灰", "w": "W", "exusiai": "能天使"}
COLORS = {"amiya": "#e87a90", "kaltsit": "#5b8c5a", "silverash": "#4a6fa5",
          "w": "#c0392b", "exusiai": "#e6a23c"}


def parse_sft_log(path: Path) -> dict:
    """从 SFT 日志解析 {operator: [(epoch, val_loss), ...]}"""
    data = {op: [] for op in OPERATORS}
    pat = re.compile(r"\[SFT\]\[(\w+)\] epoch (\d+) 结束，val_loss=([\d.]+)")
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pat.search(line)
        if m and m.group(1) in data:
            data[m.group(1)].append((int(m.group(2)), float(m.group(3))))
    return data


def parse_dpo_log(path: Path) -> dict:
    """从 DPO 日志解析 {operator: [(epoch, loss, margin), ...]}"""
    data = {op: [] for op in OPERATORS}
    pat = re.compile(r"\[DPO\]\[(\w+)\] epoch (\d+) 结束，loss=([\d.]+)，reward_margin=([-\d.]+)")
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pat.search(line)
        if m and m.group(1) in data:
            data[m.group(1)].append((int(m.group(2)), float(m.group(3)), float(m.group(4))))
    return data


def chart_loss_curves():
    """图 1：SFT val_loss 与 DPO loss/reward_margin 双面板曲线。"""
    sft = parse_sft_log(EXP / "logs" / "sft.log")
    dpo = parse_dpo_log(EXP / "logs" / "dpo.log")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for op, points in sft.items():
        if points:
            xs, ys = zip(*points)
            axes[0].plot(xs, ys, marker="o", ms=4, label=OP_CN[op], color=COLORS[op])
    axes[0].set_title("SFT：验证集 loss（10 epoch）")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("val_loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for op, points in dpo.items():
        if points:
            xs = [p[0] for p in points]
            axes[1].plot(xs, [p[1] for p in points], marker="o", ms=4,
                         label=OP_CN[op], color=COLORS[op])
            axes[2].plot(xs, [p[2] for p in points], marker="s", ms=4,
                         label=OP_CN[op], color=COLORS[op])
    axes[1].set_title("DPO：训练 loss（5 epoch）")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[2].set_title("DPO：reward_margin ↑（chosen 优于 rejected 的程度）")
    axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("reward_margin")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(EXP / "loss_curves.png", dpi=150)
    plt.close(fig)
    print("[图表] loss_curves.png")


def chart_loss_curves_4b8bit():
    """图 1b：4B 8-bit 主线（r18 收官权重）的 SFT val_loss 与 DPO loss/reward_margin。

    训练曾中断续跑，日志分散在多个文件；按时间顺序解析，同一 (operator, epoch)
    以后出现的记录为准（被中止的旧尝试自动被续跑结果覆盖）。
    """
    log_files = [
        ROOT / "logs" / "train_8bit_exusiai.log",
        ROOT / "logs" / "train_8bit_all.log",
        ROOT / "logs" / "train_8bit_rest.log",
        ROOT / "logs" / "train_8bit_rest2.log",
        ROOT / "logs" / "train_8bit_rest3.log",
    ]
    sft = {op: {} for op in OPERATORS}  # op -> {epoch: val_loss}
    dpo = {op: {} for op in OPERATORS}  # op -> {epoch: (loss, margin)}
    pat_sft = re.compile(r"\[SFT\]\[(\w+)\] epoch (\d+) 结束，val_loss=([\d.]+)")
    pat_dpo = re.compile(r"\[DPO\]\[(\w+)\] epoch (\d+) 结束，loss=([\d.]+)，reward_margin=([-\d.]+)")
    for path in log_files:
        if not path.exists():
            print(f"[警告] 日志缺失，跳过：{path}")
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = pat_sft.search(line)
            if m and m.group(1) in sft:
                sft[m.group(1)][int(m.group(2))] = float(m.group(3))
                continue
            m = pat_dpo.search(line)
            if m and m.group(1) in dpo:
                dpo[m.group(1)][int(m.group(2))] = (float(m.group(3)), float(m.group(4)))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for op, epochs in sft.items():
        if epochs:
            xs = sorted(epochs)
            axes[0].plot(xs, [epochs[e] for e in xs], marker="o", ms=4,
                         label=OP_CN[op], color=COLORS[op])
    axes[0].set_title("SFT：验证集 loss（4B 8-bit，10 epoch）")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("val_loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for op, epochs in dpo.items():
        if epochs:
            xs = sorted(epochs)
            axes[1].plot(xs, [epochs[e][0] for e in xs], marker="o", ms=4,
                         label=OP_CN[op], color=COLORS[op])
            axes[2].plot(xs, [epochs[e][1] for e in xs], marker="s", ms=4,
                         label=OP_CN[op], color=COLORS[op])
    axes[1].set_title("DPO：训练 loss（4B 8-bit，5 epoch）")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[2].set_title("DPO：reward_margin（chosen 优于 rejected 的程度，越高越好）")
    axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("reward_margin")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(EXP / "loss_curves_4b8bit.png", dpi=150)
    plt.close(fig)
    print("[图表] loss_curves_4b8bit.png")


def load_summary(path: Path) -> dict:
    """读评测结果 json，返回 {operator: {category: (得分, 满分), ...}, ...}。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    summary = raw["summary"] if "summary" in raw else raw
    # summary 结构兼容：可能是 {op: {cat: [score,total]}} 或带 total 字段，这里统一从 details 重算
    details = raw.get("details", [])
    out = {}
    for r in details:
        op, cat = r["operator"], r["category"]
        out.setdefault(op, {}).setdefault(cat, [0, 0])
        out[op][cat][1] += 1
        out[op][cat][0] += int(r.get("score", 0))
    return out


def chart_base_sft_dpo():
    """图 2：基座 vs SFT vs SFT+DPO 分组柱状图（按题型 + 总分）。"""
    stages = [("基座\n(无微调)", "results_base.json"),
              ("SFT", "results_sft.json"),
              ("SFT+DPO", "results_sft_dpo.json")]
    cats = [("style", "风格(40)"), ("memory", "记忆(30)"), ("boundary", "边界(30)"), ("total", "总分(100)")]

    matrix = []  # [stage][cat] = score
    for _, fname in stages:
        summ = load_summary(EXP / fname)
        row = []
        for cat, _ in cats:
            if cat == "total":
                # 总分 = 该阶段所有干员所有题型得分之和
                row.append(sum(cnt for op_data in summ.values()
                               for cnt, _ in op_data.values()))
            else:
                row.append(sum(op_data.get(cat, [0, 0])[0] for op_data in summ.values()))
        matrix.append(row)

    fig, ax = plt.subplots(figsize=(9, 5))
    n_cats, n_stages = len(cats), len(stages)
    width = 0.25
    stage_colors = ["#999999", "#4a6fa5", "#c0392b"]
    for i, ((label, _), row) in enumerate(zip(stages, matrix)):
        xs = [x + i * width for x in range(n_cats)]
        bars = ax.bar(xs, row, width, label=label, color=stage_colors[i])
        for b, v in zip(bars, row):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5, str(v),
                    ha="center", fontsize=9)
    ax.set_xticks([x + width for x in range(n_cats)])
    ax.set_xticklabels([label for _, label in cats])
    ax.set_ylabel("得分")
    ax.set_title("100 题自动评测：基座 vs SFT vs SFT+DPO")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(EXP / "base_sft_dpo.png", dpi=150)
    plt.close(fig)
    print("[图表] base_sft_dpo.png")


def chart_version_trajectory():
    """图 3：优化迭代轨迹（历次版本总分，数据见 PLAN.md 9.3 实测记录）。"""
    versions = [("0.5B\n旧数据", 29), ("0.5B\n新数据", 35), ("1.5B v1", 39),
                ("1.5B v2\n边界进SFT", 37), ("1.5B v3\n问法多样化", 47)]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    xs = range(len(versions))
    bars = ax.bar(xs, [v for _, v in versions], color="#4a6fa5")
    for b, (_, v) in zip(bars, versions):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, str(v), ha="center", fontsize=11)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([k for k, _ in versions])
    ax.set_ylabel("总分（满分 100）")
    ax.set_ylim(0, 60)
    ax.set_title("优化迭代轨迹：数据 → 基座 → 边界三轮诊断")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(EXP / "version_trajectory.png", dpi=150)
    plt.close(fig)
    print("[图表] version_trajectory.png")


def chart_blind():
    """图 4（可选）：人工盲测结果，支持多评委聚合。文件不存在时跳过。"""
    path = EXP / "blind_results.json"
    if not path.exists():
        print("[图表] blind_results.json 不存在，跳过盲测图（先跑 tools/blind_test.py）")
        return
    raw = json.loads(path.read_text(encoding="utf-8"))
    # 兼容旧版单评委格式（{"rounds": [...], "summary": {...}}）
    judges = raw.get("judges") or [{"name": raw.get("judge", "本机评委"),
                                    "rounds": raw["rounds"],
                                    "summary": raw["summary"]}]

    base_win = sum(j["summary"]["base_win"] for j in judges)
    tuned_win = sum(j["summary"]["tuned_win"] for j in judges)
    tie = sum(j["summary"]["tie"] for j in judges)
    n_rounds = len(judges[0]["rounds"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # 左：全部评委的总票分布
    bars = axes[0].bar(["基座更优", "平手", "微调更优"], [base_win, tie, tuned_win],
                       color=["#999999", "#cccccc", "#c0392b"])
    for b, v in zip(bars, [base_win, tie, tuned_win]):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.1, str(v),
                     ha="center", fontsize=12)
    axes[0].set_title(f"总票分布（{len(judges)} 位评委 × {n_rounds} 轮）")
    axes[0].set_ylabel("票数")

    # 右：每位评委投给微调模型的胜场数（看出评委间一致性）
    names = [j["name"] for j in judges]
    tuned_wins = [j["summary"]["tuned_win"] for j in judges]
    bars2 = axes[1].bar(names, tuned_wins, color="#4a6fa5")
    for b, v in zip(bars2, tuned_wins):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.05, str(v),
                     ha="center", fontsize=11)
    axes[1].axhline(n_rounds / 2, ls="--", color="#999999", alpha=0.7)
    axes[1].text(0.02, (n_rounds / 2 + 0.1) / (n_rounds + 1), "随机水平",
                 transform=axes[1].transAxes, fontsize=9, color="#666666")
    axes[1].set_ylim(0, n_rounds + 1)
    axes[1].set_title(f"各评委投给微调的胜场（满分 {n_rounds}）")
    axes[1].set_ylabel("微调胜场")

    fig.suptitle("人工盲测：基座 vs 微调（A/B 乱序，评委不知归属）", y=1.02)
    fig.tight_layout()
    fig.savefig(EXP / "blind_test.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[图表] blind_test.png")


if __name__ == "__main__":
    chart_loss_curves()
    chart_loss_curves_4b8bit()
    chart_base_sft_dpo()
    chart_version_trajectory()
    chart_blind()
    print("[完成] 图表输出到 docs/experiments/")
