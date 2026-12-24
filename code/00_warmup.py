# -*- coding: utf-8 -*-
"""
00_warmup.py —— pandas 第一次试手（12/24 任务③）
数据：data/sample_mini.csv —— 32 行迷你轨迹数据（玩具版 NGSIM）
     3 辆车，其中 2 号车在第 8 帧左右从车道 2 换到了车道 3（一次换道事件！）
运行：在项目根目录执行  python code\00_warmup.py

列含义（和 NGSIM 真实数据一一对应）：
    Vehicle_ID 车辆编号 | Frame_ID 帧编号（每 0.1 秒一帧）
    Local_X 横向位置（左右，米）| Local_Y 纵向位置（沿路前进，米）
    v_Vel 速度（米/秒）| Lane_ID 当前所在车道编号
"""
from pathlib import Path

import pandas as pd

# 用 __file__ 定位数据文件，这样在任何目录下运行都不会找错路径
DATA = Path(__file__).resolve().parent.parent / "data" / "sample_mini.csv"

# 【1】读入 CSV：一行代码把文件变成一张可操作的"表"（DataFrame）
df = pd.read_csv(DATA)

print("=" * 56)
print("【1】表的形状（行数, 列数）：", df.shape)
print("    列名：", list(df.columns))

print("=" * 56)
print("【2】前 5 行长什么样：")
print(df.head().to_string(index=False))

print("=" * 56)
print("【3】一共几辆车？")
print("   ", df["Vehicle_ID"].nunique(), "辆，编号是：", sorted(df["Vehicle_ID"].unique()))
print("    每辆车各占多少行：")
print(df["Vehicle_ID"].value_counts().sort_index().to_string())

print("=" * 56)
print("【4】2 号车换道的完整过程（Local_X 从 5.6 涨到 9.3，Lane_ID 从 2 变 3）：")
v2 = df[df["Vehicle_ID"] == 2]
print(v2[["Frame_ID", "Local_X", "Local_Y", "Lane_ID"]].to_string(index=False))

print("=" * 56)
print("【5】一行代码自动'抓出所有换道时刻'——毕设的核心操作预演：")
# 先按车、再按时间排序（真实数据顺序可能乱，必须先排）
df = df.sort_values(["Vehicle_ID", "Frame_ID"])
# 对每辆车的 Lane_ID 做差分：不为 0 的那一行，就是"车道编号发生了变化"
df["Lane_change"] = df.groupby("Vehicle_ID")["Lane_ID"].diff().fillna(0)
changes = df[df["Lane_change"] != 0]
print(changes[["Vehicle_ID", "Frame_ID", "Local_X", "Lane_ID"]].to_string(index=False))
print()
print("    → 32 行玩具数据里，换道事件被我们抓到了！")
print("    → 毕设要做的，就是把同样的操作放到 1185 万行 NGSIM 上，")
print("       再把'换道前 2 秒的轨迹'拿出来做预测。")
