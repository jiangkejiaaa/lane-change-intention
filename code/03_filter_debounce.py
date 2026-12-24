# -*- coding: utf-8 -*-
"""
03_filter_debounce.py —— 防抖动过滤（加分题 v2，12/24）
任务：从 1805 个换道事件里剔除"抄写员手抖"造成的假跳变
方法：跳变后再看 10 帧（1 秒），还在新车道 → 真换道；否则丢弃
输入：data/raw/ 三个 txt（需要在完整轨迹上算 shift）
输出：data/lane_changes_filtered.csv（过滤后的真换道事件）
运行：python code\03_filter_debounce.py
"""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT = Path(__file__).resolve().parent.parent / "data" / "lane_changes_filtered.csv"

COLS = ["Vehicle_ID", "Frame_ID", "Total_Frames", "Global_Time",
        "Local_X", "Local_Y", "Global_X", "Global_Y",
        "v_Length", "v_Width", "v_Class", "v_Vel", "v_Acc",
        "Lane_ID", "Preceeding", "Following", "Space_Hdwy", "Time_Hdwy"]
MAINLINE = [1, 2, 3, 4, 5]
LOOKAHEAD = 10   # 往后看 10 帧 = 1 秒

# ---------- 第 1 步：读入三个时段（和 02 完全一样） ----------
frames = []
for f in sorted(RAW.rglob("*.txt")):
    period = f.parent.name
    df = pd.read_csv(f, sep=r"\s+", header=None, names=COLS)
    df["period"] = period
    frames.append(df)
    print(f"    读入 {period}:{len(df):,} 行")
data = pd.concat(frames, ignore_index=True)
print(f"    合计：{len(data):,} 行")

# ---------- 第 2 步：复用 02 的全部逻辑，拿到 1805 个候选事件 ----------
data = data.sort_values(["period", "Vehicle_ID", "Frame_ID"])
data["lane_change"] = data.groupby(["period", "Vehicle_ID"])["Lane_ID"].diff().fillna(0)

# ---------- 第 3 步：核心新招——往后看 10 帧（TODO 1~2） ----------
# 在每辆车自己的时间线上，把"往后第 10 行"的 Lane_ID 对齐到当前行
# TODO 1：往未来看 10 帧（负号 = 未来）。分组键别忘了复合键！

data["lane_ahead"] = data.groupby(["period","Vehicle_ID"])["Lane_ID"].shift(-LOOKAHEAD)
changes = data[data["lane_change"] != 0].copy()
changes["from_lane"] = (changes["Lane_ID"] - changes["lane_change"]).astype(int)
changes["to_lane"] = changes["Lane_ID"].astype(int)
changes = changes[changes["from_lane"].isin(MAINLINE) & changes["to_lane"].isin(MAINLINE)]
print(f"候选事件（复现 02 的结果）：{len(changes)}")
# TODO 2：跳变行上的"10 帧后车道"，等于同一条记录上的 lane_ahead
#         所以直接在 changes 上取这一列即可（02 里我们没在 data 上加过这列，
#         但 changes 是从 data 筛出来的——行对行，直接取）
changes["lane_after_1s"] = changes["lane_ahead"].fillna(changes["Lane_ID"])
# ---------- 第 4 步：判决（TODO 3） ----------
# 真换道：1 秒后还待在 to_lane 上
# TODO 3：保留 lane_after_1s == to_lane 的事件，存到 kept
kept = changes[changes["lane_after_1s"] == changes["to_lane"]]

# ---------- 第 5 步：输出 ----------
keep_cols = ["period", "Vehicle_ID", "Frame_ID", "Global_Time",
             "from_lane", "to_lane", "direction", "Local_X", "Local_Y", "v_Vel"]
kept = kept.copy()          # 明确声明：这是独立的一份，我要在它上面干活
kept["direction"] = "right"
kept.loc[kept["to_lane"] < kept["from_lane"], "direction"] = "left"
result = kept[keep_cols].sort_values(["period", "Frame_ID", "Vehicle_ID"])
result.to_csv(OUT, index=False, encoding="utf-8")

print("=" * 60)
print(f"过滤前：{len(changes)} 次")
print(f"过滤后：{len(kept)} 次（写入 data/lane_changes_filtered.csv）")
print(f"剔除假跳变：{len(changes) - len(kept)} 次")
print("分时段统计（过滤后）：")
print(result["period"].value_counts().sort_index().to_string())
print("方向分布（过滤后）：")
print(result["direction"].value_counts().to_string())