# -*- coding: utf-8 -*-
"""
数据集完整性校验：data/processed/ 下 4 个主 jsonl。

检查项（逐行）：
    1. 每行可被 json.loads 解析；
    2. 字段齐全：SFT 必须有 system/prompt/response，DPO 必须有
       system/prompt/chosen/rejected；
    3. 无空 response / 空 chosen / 空 rejected（空 prompt 也报错）；
    4. SFT 无 prompt 与 response 完全相同的行；
    5. DPO 无 chosen == rejected 的行；
    6. 元叙述正则扫描（修复轮 2）：SFT 的 response、DPO 的 chosen 禁止
       出现"主线 X-X / 主线任务 / act10d5 / side xx / story_xxx / 密录"
       等关卡编号模式（rejected 故意含元叙述负样本、system 注入块须与
       推理端一致，这两处不扫）。

用法：
    python data/validate_dataset.py            # 校验全部 4 个主文件
退出码：0 = 全部通过；1 = 存在错误。
"""

import json
import re
import sys
from pathlib import Path

PROCESSED_DIR = Path(__file__).resolve().parent / "processed"

# 元叙述模式：与 build_dataset.py 的 META_NARRATION_PAT 保持一致
META_NARRATION_PAT = re.compile(
    r"主线\s*\d|主线任务|act\d+d?\d*|side\s*\d|story_\w+|密录")

# 文件名 -> (必需字段, 回复字段列表, 是否 DPO)
FILE_RULES = {
    "sft_train.jsonl": (["system", "prompt", "response"], ["response"], False),
    "sft_val.jsonl": (["system", "prompt", "response"], ["response"], False),
    "dpo_train.jsonl": (["system", "prompt", "chosen", "rejected"],
                        ["chosen", "rejected"], True),
    "dpo_val.jsonl": (["system", "prompt", "chosen", "rejected"],
                      ["chosen", "rejected"], True),
}


def validate_file(path: Path, required: list[str], reply_fields: list[str],
                  is_dpo: bool) -> tuple[int, list[str], int]:
    """校验单个 jsonl，返回 (行数, 错误列表, 元叙述命中数)。

    错误带行号，最多收 20 条；元叙述扫描只针对 reply_fields
    （SFT=response，DPO=chosen/rejected 中的 chosen——见 FILE_RULES，
    rejected 是故意构造的负样本，不扫）。
    """
    errors: list[str] = []
    meta_hits = 0
    n = 0
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            n += 1
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"第{lineno}行：JSON 解析失败（{e}）")
                continue
            for field in required:
                if field not in r:
                    errors.append(f"第{lineno}行：缺字段 {field}")
            if not str(r.get("prompt", "")).strip():
                errors.append(f"第{lineno}行：prompt 为空")
            for field in reply_fields:
                if not str(r.get(field, "")).strip():
                    errors.append(f"第{lineno}行：{field} 为空")
            # 元叙述扫描：只扫"模型应学会的回复"字段
            scan_fields = ["chosen"] if is_dpo else ["response"]
            for field in scan_fields:
                if META_NARRATION_PAT.search(str(r.get(field, ""))):
                    meta_hits += 1
                    if meta_hits <= 5:
                        errors.append(
                            f"第{lineno}行：{field} 含元叙述字样"
                            f"（{META_NARRATION_PAT.search(str(r[field])).group()}）")
            if is_dpo:
                if r.get("chosen") == r.get("rejected"):
                    errors.append(f"第{lineno}行：chosen 与 rejected 完全相同")
            else:
                if r.get("prompt") == r.get("response"):
                    errors.append(f"第{lineno}行：prompt 与 response 完全相同")
            if len(errors) >= 20:
                errors.append("……错误过多，后续行不再逐个报告")
                break
    return n, errors, meta_hits


def main() -> int:
    total_ok = True
    for name, (required, reply_fields, is_dpo) in FILE_RULES.items():
        path = PROCESSED_DIR / name
        if not path.exists():
            print(f"[错误] 文件不存在：{path}")
            total_ok = False
            continue
        n, errors, meta_hits = validate_file(path, required, reply_fields,
                                             is_dpo)
        scan_field = "chosen" if is_dpo else "response"
        print(f"  {name}: 元叙述正则扫描（{scan_field} 字段）命中 {meta_hits} 条"
              f"{'（应为 0）' if meta_hits == 0 else '——超标！'}")
        if errors:
            total_ok = False
            print(f"[失败] {name}（{n} 行，{len(errors)} 个问题）：")
            for e in errors:
                print(f"    - {e}")
        else:
            print(f"[通过] {name}：{n} 行全部合规")
    print()
    if total_ok:
        print("全部校验通过。")
        return 0
    print("存在数据质量问题，请修复后重新生成。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
