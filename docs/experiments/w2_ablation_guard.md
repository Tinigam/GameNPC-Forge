# W2 消融保护记录：DPO 数据版本回切

## 背景

W2 消融（`configs/sft_w2_ep6.yaml` + `configs/dpo_w2_ep3.yaml`，阿米娅+能天使）
的设计前提是「数据与 r18 完全相同，唯一变量是提速六件套超参」
（epochs 10→6 / 5→3、max_len 512→384、batch 2→4）。

## 发现的问题

03:08 为备战 W4 用 W3/W3b 版 `build_dataset.py` 重建了 `data/processed/`，
此时 W2 链式训练（01:13 启动）仍在跑：阿米娅 SFT 已结束（03:00 存档），
能天使 SFT 进行中，DPO 尚未开始。DPO 是独立进程（`&&` 链），
启动时会读取 03:08 的新数据，消融将被污染。

## 时间线判定（能天使 SFT 用哪版数据）

- 03:00:11 阿米娅 adapter 存档 → 能天使数据加载随后数秒内完成
- 03:08:32 processed/ 重建落地
- 结论：能天使 SFT 加载的是旧数据（时间线推断；两版样本量
  182 vs 192 经 ceil(N/16) 均为 12 step/epoch，无法从步数反查，特此注明）

## 处置

1. 从 git 4c67941 提取 W3/W3b 之前的 `build_dataset.py`
   → `data/build_dataset_r18.py`（仅改输出目录为 `processed_r18`）。
2. 确定性复刻：同一 `random.seed(42)`、同一 `data/raw/` 输入（自 08-09 未变），
   产物即 r18 训练时所用数据。样本量核对（旧 vs 新）：
   - 阿米娅 SFT 190 vs 201，DPO 127 vs 132
   - 能天使 SFT 182 vs 192，DPO 125 vs 130
3. `configs/dpo_w2_ep3.yaml` 的 `data_dir` 改为 `data/processed_r18`
   （DPO 进程在 SFT 结束后启动，届时读取该配置，YAML 解析已验证）。

## 结果

W2 消融恢复纯净：阿米娅全程旧数据；能天使 SFT 旧数据（时间线推断）、
DPO 旧数据（配置回切）。r20 判词与 r19 的逐题配对因此只反映
提速超参的影响。新数据（W3/W3b）的疗效由 W4 主训练后的 r21 起检验。
