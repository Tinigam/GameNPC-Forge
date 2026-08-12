# -*- coding: utf-8 -*-
"""
实验清单工具：让每次训练/出题可追溯到"哪个配置 + 哪份数据 + 哪个代码版本"。

设计说明：这是轻量本地方案——一条 append-only 的 jsonl 记录文件
（docs/experiments/manifest.jsonl），不引入 DVC/MLflow 等重型工具。
每条记录把一次实验钉在三个可复现锚点上：
    config_sha256  训练配置文件内容哈希（改一行配置哈希就变）
    data_sha256    对应训练数据文件内容哈希（sft/dpo 按 kind+operator
                   自动定位 data/processed/by_operator/ 下的 train 文件）
    git_commit     当前代码版本（git rev-parse --short HEAD，失败记 null）

用法：
    # 记录一次实验
    ./.venv/Scripts/python tools/experiment_manifest.py record \
        --kind sft --operator amiya --config configs/sft_4b_8bit.yaml \
        --notes "4B 8bit 首轮"
    # 查看全部记录
    ./.venv/Scripts/python tools/experiment_manifest.py list
"""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "docs" / "experiments" / "manifest.jsonl"

# kind -> 训练数据文件名模板（与 data/build_dataset.py 输出布局一致）
DATA_PATTERNS = {
    "sft": "sft_{op}_train.jsonl",
    "dpo": "dpo_{op}_train.jsonl",
}


def sha256_of(path: Path) -> str:
    """文件内容的 sha256（分块读，防大文件占内存）。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    """当前短 commit；不在 git 仓库或 git 不可用时返回 None。"""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def cmd_record(args) -> int:
    config_path = (ROOT / args.config).resolve()
    if not config_path.exists():
        print(f"找不到配置文件：{args.config}")
        return 1
    data_file = ROOT / "data" / "processed" / "by_operator" / \
        DATA_PATTERNS[args.kind].format(op=args.operator)
    # 数据文件可能被清理（gitignore 范围内），缺失时记 null 并提示，不阻断记录
    # 路径统一存 forward slash，保证清单跨 Windows/Linux 可读
    data_rel = data_file.relative_to(ROOT).as_posix()
    if data_file.exists():
        data_sha = sha256_of(data_file)
    else:
        data_sha = None
        print(f"[提示] 数据文件不存在：{data_rel}，data_sha256 记为 null")

    rec = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": args.kind,
        "operator": args.operator,
        "config_path": args.config,
        "config_sha256": sha256_of(config_path),
        "data_path": data_rel,
        "data_sha256": data_sha,
        "git_commit": git_commit(),
        "notes": args.notes or "",
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[记录] 已追加到 {MANIFEST.relative_to(ROOT)}")
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    return 0


def cmd_list(_args) -> int:
    if not MANIFEST.exists():
        print(f"暂无记录（{MANIFEST.relative_to(ROOT)} 不存在）")
        return 0
    rows = [json.loads(line) for line in
            MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        print("暂无记录")
        return 0
    # 表格列：时间 / 类型 / 干员 / 配置哈希 / 数据哈希 / commit / 备注
    headers = ["ts", "kind", "operator", "config", "data", "commit", "notes"]
    cells = [[r.get("ts", ""), r.get("kind", ""), r.get("operator", ""),
              (r.get("config_sha256") or "-")[:8],
              (r.get("data_sha256") or "-")[:8],
              r.get("git_commit") or "-",
              (r.get("notes") or "")[:40]] for r in rows]
    widths = [max(len(str(x)) for x in [h] + [c[i] for c in cells])
              for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print(fmt.format(*["-" * w for w in widths]))
    for c in cells:
        print(fmt.format(*c))
    print(f"\n共 {len(rows)} 条记录（{MANIFEST.relative_to(ROOT)}）")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record", help="追加一条实验记录")
    p_rec.add_argument("--kind", required=True, choices=sorted(DATA_PATTERNS),
                       help="实验类型（决定定位哪份训练数据）")
    p_rec.add_argument("--operator", required=True,
                       help="干员 key，如 amiya / kaltsit / silverash / w / exusiai")
    p_rec.add_argument("--config", required=True, help="配置文件路径（相对项目根）")
    p_rec.add_argument("--notes", default="", help="自由备注")
    p_rec.set_defaults(func=cmd_record)

    p_list = sub.add_parser("list", help="打印现有记录表格")
    p_list.set_defaults(func=cmd_list)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
