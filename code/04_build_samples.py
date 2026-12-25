# -*- coding: utf-8 -*-
"""
04_build_samples.py —— 构造换道样本数据集（12/25 里程碑⑤）
每个样本 = (一辆车, 一个时刻 t)，9 个过去特征 + 1 个未来标签
输入：data/raw/ 三个 txt + data/lane_changes_filtered.csv（1670 个真换道事件）
输出：data/lane_samples.csv
运行：在项目根目录执行  python code\04_build_samples.py（约 15 秒）
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
EVENTS = ROOT / "data" / "lane_changes_filtered.csv"
OUT = ROOT / "data" / "lane_samples.csv"

FULL = ["Vehicle_ID", "Frame_ID", "Total_Frames", "Global_Time",
        "Local_X", "Local_Y", "Global_X", "Global_Y",
        "v_Length", "v_Width", "v_Class", "v_Vel", "v_Acc",
        "Lane_ID", "Preceeding", "Following", "Space_Hdwy", "Time_Hdwy"]
USE = ["Vehicle_ID", "Frame_ID", "Local_X", "Local_Y", "v_Vel", "v_Acc", "Lane_ID", "Space_Hdwy"]

W = 20             # 观察窗口（帧）：过去 2 秒
H = 20             # 预测时域（帧）：未来 2 秒
NEG_PER_POS = 6    # 每个正样本配几个负样本
SEED = 42          # 随机种子：同样种子 → 同样的负样本，结果可复现

# ---------- 第 1 步：读入全量轨迹（只留要用的列，省内存） ----------
frames = []
for f in sorted(RAW.rglob("*.txt")):
    period = f.parent.name
    df = pd.read_csv(f, sep=r"\s+", header=None, names=FULL, usecols=USE)
    df["period"] = period
    frames.append(df)
data = pd.concat(frames, ignore_index=True)
data = data.sort_values(["period", "Vehicle_ID", "Frame_ID"]).reset_index(drop=True)
print(f"全量轨迹：{len(data):,} 行")

# ---------- 第 2 步：读入真换道事件，给每辆车建"小表" ----------
events = pd.read_csv(EVENTS)
print(f"真换道事件：{len(events)} 个")

groups = {}
for (p, v), g in data.groupby(["period", "Vehicle_ID"], sort=False):
    groups[(p, v)] = g.reset_index(drop=True)
print(f"车辆轨迹：{len(groups)} 条")


def make_window(g, t):
    """取锚点 t 之前的 W 帧窗口（含 t）。窗口不完整（帧数不够/有丢帧）→ None"""
    win = g[(g["Frame_ID"] >= t - W + 1) & (g["Frame_ID"] <= t)]
    if len(win) != W:
        return None
    if int(win["Frame_ID"].iloc[-1]) - int(win["Frame_ID"].iloc[0]) != W - 1:
        return None
    return win


def window_features(win):
    """从 20 帧窗口里算 9 个特征"""
    lat = win["Local_X"].to_numpy(dtype=float)
    # TODO 2：横向速度（英尺/秒）= 相邻两帧 Local_X 之差 ÷ 帧间隔（0.1 秒）
    lat_vel = np.diff(lat) / 0.1
    return {
        "v_vel_mean": float(win["v_Vel"].mean()),        # 平均速度
        "v_vel_std": float(win["v_Vel"].std()),          # 速度波动
        "v_vel_last": float(win["v_Vel"].iloc[-1]),      # 当前速度
        "v_acc_mean": float(win["v_Acc"].mean()),        # 平均加速度
        "local_x_last": float(lat[-1]),                  # 当前横向位置
        "lat_vel_mean": float(lat_vel.mean()),           # 平均横向速度（漂移趋势）
        "lat_vel_last": float(lat_vel[-1]),              # 最近一帧横向速度（突然动作）
        "space_hdwy_mean": float(win["Space_Hdwy"].mean()),   # 平均车头间距
        "lane_id": int(win["Lane_ID"].iloc[-1]),         # 当前车道
    }


# ---------- 第 3 步：正样本（锚点 = 事件帧 − H） ----------
pos = []
skipped = 0
for e in events.itertuples(index=False):
    key = (e.period, e.Vehicle_ID)
    # TODO 1：锚点帧 = 事件帧往前推 H 帧（"换道前 2 秒的那一刻"）
    t = int(e.Frame_ID) - H
    win = make_window(groups[key], t)
    if win is None:
        skipped += 1
        continue
    pos.append({"period": key[0], "Vehicle_ID": int(e.Vehicle_ID), "anchor_frame": t,
                "label": 1, "direction": e.direction, **window_features(win)})
print(f"正样本：{len(pos)} 个（窗口不完整跳过 {skipped} 个）")

# ---------- 第 4 步：负样本（随机锚点 + 清场规则） ----------
event_frames = events.groupby(["period", "Vehicle_ID"])["Frame_ID"].apply(
    lambda s: np.sort(s.to_numpy())).to_dict()

rng = np.random.default_rng(SEED)          # 固定种子的随机数发生器
keys = sorted(groups.keys())
neg_target = NEG_PER_POS * len(pos)
negs = []
attempts = 0
while len(negs) < neg_target:
    attempts += 1
    key = keys[int(rng.integers(len(keys)))]           # 随机挑一辆车
    g = groups[key]
    first = int(g["Frame_ID"].iloc[0])
    last = int(g["Frame_ID"].iloc[-1])
    # TODO 3：锚点合法范围——前面要够 W−1 帧历史，后面要够 H 帧未来
    lo = first + W - 1
    hi = last - H
    if hi < lo:
        continue
    t = int(rng.integers(lo, hi + 1))                  # 在合法范围内随机抽时刻
    win = make_window(g, t)
    if win is None:
        continue
    # TODO 4：清场规则——这辆车在 [t−W+1, t+H] 里有过换道就不算干净负样本，跳过
    fut = event_frames.get(key)
    if fut is not None and np.any((fut >= t - W + 1) & (fut <= t + H)):
        continue
    negs.append({"period": key[0], "Vehicle_ID": int(key[1]), "anchor_frame": t,
                 "label": 0, "direction": "none", **window_features(win)})
print(f"负样本：{len(negs)} 个（尝试 {attempts} 次）")

# ---------- 第 5 步：拼装、打乱、落盘 ----------
cols = ["period", "Vehicle_ID", "anchor_frame", "label", "direction",
        "v_vel_mean", "v_vel_std", "v_vel_last", "v_acc_mean", "local_x_last",
        "lat_vel_mean", "lat_vel_last", "space_hdwy_mean", "lane_id"]
df = pd.concat([pd.DataFrame(pos), pd.DataFrame(negs)], ignore_index=True)[cols]
df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)   # 打乱：别让正样本挤在末尾
df.to_csv(OUT, index=False, encoding="utf-8")

print("=" * 60)
print(f"样本总数：{len(df):,} 条 → data/lane_samples.csv")
print(df["label"].value_counts().to_string())
print(df.groupby(["period", "label"]).size().to_string())
print(df[df["label"] == 1]["direction"].value_counts().to_string())