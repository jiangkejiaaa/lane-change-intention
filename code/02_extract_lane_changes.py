# -*- coding: utf-8 -*-
"""
02_extract_lane_changes.py —— 从 NGSIM US-101 提取换道事件（12/24 里程碑④）
输入：data/raw/vehicle-trajectory-data/*/trajectories-*.txt（3 个时段，约 410 万行）
输出：data/lane_changes.csv（每行 = 一次主线车道间的换道事件）
运行：在项目根目录执行  python code\02_extract_lane_checks.py ←（别照抄这行，文件名以你建的为准）
预计 4~6 分钟：读三个大文件 + 排序 410 万行，慢是正常的
"""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT = Path(__file__).resolve().parent.parent / "data" / "lane_changes.csv"

COLS = ["Vehicle_ID", "Frame_ID", "Total_Frames", "Global_Time",
        "Local_X", "Local_Y", "Global_X", "Global_Y",
        "v_Length", "v_Width", "v_Class", "v_Vel", "v_Acc",
        "Lane_ID", "Preceeding", "Following", "Space_Hdwy", "Time_Hdwy"]

MAINLINE = [1, 2, 3, 4, 5]   # 主线车道（1 是 HOV）；6~8 是辅助/匝道车道，不算换道

# ---------- 第 1 步：读入 3 个时段并合并 ----------
frames = []
for f in sorted(RAW.rglob("*.txt")):
    period = f.parent.name                       # 例如 "0750am-0805am"
    df = pd.read_csv(f, sep=r"\s+", header=None, names=COLS)
    df["period"] = period                        # 记住每行来自哪个时段
    frames.append(df)
    print(f"    读入 {period}：{len(df):,} 行")
data = pd.concat(frames, ignore_index=True)
print(f"    三个时段合计：{len(data):,} 行")

# 顺带验证一件事：车道编号是不是从左到右递增（Lane 1 应该 Local_X 最小）
print("每条车道的平均横向位置 Local_X：")
print(data.groupby("Lane_ID")["Local_X"].mean().round(1).to_string())

# ---------- 第 2 步：找跳变（你来填 TODO 1~3） ----------
# TODO 1：按 车辆、时间 两列排序（和 00_warmup 第【5】段完全同一句）
data = data.sort_values(["period","Vehicle_ID", "Frame_ID"])

# TODO 2：对每辆车的 Lane_ID 做差分，存到新列 lane_change
#   （00_warmup 第【5】段的原句，别忘了 fillna(0)）

data["lane_change"] = data.groupby(["period","Vehicle_ID"])["Lane_ID"].diff().fillna(0)

# TODO 3：只保留 lane_change 不为 0 的行，存到 changes
changes = data[data["lane_change"] != 0]

# ---------- 第 3 步：还原跳变前后车道（TODO 4~5） ----------
changes = changes.copy()   # 防止 pandas 的"在切片上改列"警告
# TODO 4：跳变前车道 = 当前 Lane_ID − lane_change（设计说明第 3 条）
changes["from_lane"] = changes["Lane_ID"] - changes["lane_change"]
changes["to_lane"] = changes["Lane_ID"]

# TODO 5：只保留 from_lane 和 to_lane 都在主线 1~5 的行
#   提示：.isin(MAINLINE) 判断在不在主线列表里；两个条件用 & 连接，各加括号
changes = changes[(changes["from_lane"].isin(MAINLINE)) & (changes["to_lane"].isin(MAINLINE))]

# 换道方向：Lane_ID 变大 = 向右（挪向慢车道），变小 = 向左
changes["direction"] = "right"
changes.loc[changes["to_lane"] < changes["from_lane"], "direction"] = "left"

# ---------- 第 4 步：输出 ----------
keep = ["period", "Vehicle_ID", "Frame_ID", "Global_Time",
        "from_lane", "to_lane", "direction", "Local_X", "Local_Y", "v_Vel"]
result = changes[keep].sort_values(["period", "Frame_ID", "Vehicle_ID"])
result.to_csv(OUT, index=False, encoding="utf-8")

print("=" * 60)
print(f"共提取换道事件 {len(result)} 次，已写入 data/lane_changes.csv")
print("分时段统计：")
print(result["period"].value_counts().sort_index().to_string())
print("方向分布：")
print(result["direction"].value_counts().to_string())
print("换道前车道分布：")
print(result["from_lane"].value_counts().sort_index().to_string())

# ---------- 加分题（v2 再做，现在不用管） ----------
# NGSIM 是人工从视频里逐帧抄写的，Lane_ID 偶尔抄错一帧，造成"假跳变"：
# 真换道后车会在新车道连续待很多帧，假跳变下一帧就跳回去了。
# 判别办法（下次一起写）：对每辆车看 Lane_ID.shift(-10)（往后看 10 行），
# 10 行之后还在 to_lane 上 → 真换道；否则丢弃。