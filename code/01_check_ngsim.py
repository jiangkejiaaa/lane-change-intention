# -*- coding: utf-8 -*-
"""
01_check_ngsim.py —— 检查下载好的 NGSIM US-101 真实数据（12/24 任务）
数据：data/raw/vehicle-trajectory-data/*/trajectories-*.txt（全量版，约 410 万行）
      洛杉矶 US-101 高速，2005-06-15，共 45 分钟，0.1 秒/帧
运行：在项目根目录执行  python code\01_check_ngsim.py
预计用时：2~4 分钟（第【3】步要完整读一个 160MB 文件，别急着关）

⚠ 重要教训（12/24 发现）：zip 里同目录的 .csv 是官方导出工具生成的，
  每个都被硬截断在 1,048,575 行（Excel 行数上限），三个时段合计丢了 23% 的数据，
  而且丢的全是每个时段的尾部——所以本项目一律使用 .txt 全量版，不碰 .csv。
  单位提醒：NGSIM 是英制——Local_X/Y、v_Length 单位是英尺，v_Vel 是英尺/秒。
"""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

# txt 没有表头，列名按官方文档（US_101_Metadata_Documentation.pdf）的顺序标注
COLS = ["Vehicle_ID", "Frame_ID", "Total_Frames", "Global_Time",
        "Local_X", "Local_Y", "Global_X", "Global_Y",
        "v_Length", "v_Width", "v_Class", "v_Vel", "v_Acc",
        "Lane_ID", "Preceeding", "Following", "Space_Hdwy", "Time_Hdwy"]

# 【1】递归找出所有 txt（全量数据）
files = sorted(RAW.rglob("*.txt"))
print("=" * 60)
print("【1】data/raw/ 下找到的 txt：")
if not files:
    print("    一个都没找到！先确认解压出了 vehicle-trajectory-data 文件夹")
    raise SystemExit(1)
for f in files:
    print(f"    {f.relative_to(RAW)}  ({f.stat().st_size / 1024 / 1024:.1f} MB)")

csvs = sorted(RAW.rglob("*.csv"))
if csvs:
    print()
    print("    ⚠ 发现旁边还有 .csv 文件——那是被截断的版本（每时段最多 1048575 行，")
    print("      少了 23% 的数据）。确认本脚本跑通后，建议把 .csv 删掉防止误用。")

# 【2】数行数：txt 是纯文本，直接数行（比 pandas 读快得多）
print("=" * 60)
print("【2】每个文件的真实行数（txt 无表头，行数=数据行数）：")
total_rows = 0
for f in files:
    with open(f, encoding="utf-8") as fh:
        n = sum(1 for _ in fh)
    print(f"    {f.name}: {n:,} 行")
    total_rows += n
print(f"    三个时段合计: {total_rows:,} 行 ≈ {total_rows / 10000:.0f} 万行")
print("    （README 里'约 1185 万行'的说法要改成这个真实值——")
print("      1185 万是 NGSIM 所有路段的合计口径，我们只用了 US-101 一段）")

# 【3】精读第一个时段（07:50–08:05）：空格分隔、无表头
print("=" * 60)
print("【3】第一个时段（07:50–08:05）的结构（读取约 1~2 分钟）：")
df = pd.read_csv(files[0], sep=r"\s+", header=None, names=COLS)
print("    形状（行, 列）：", df.shape)
show_cols = ["Vehicle_ID", "Frame_ID", "Global_Time",
             "Local_X", "Local_Y", "v_Vel", "v_Acc", "Lane_ID"]
print(df[show_cols].head(3).to_string(index=False))
print("    本时段车辆数：", df["Vehicle_ID"].nunique())
print("    车道编号分布（US-101：1 号是 HOV 车道，2~5 主线，6~8 辅助/匝道车道）：")
print(df["Lane_ID"].value_counts().sort_index().to_string())

# 【4】在全量真实数据上抓换道（和 00_warmup.py 完全同一招）
print("=" * 60)
print("【4】全量真实数据上自动抓换道事件：")
df = df.sort_values(["Vehicle_ID", "Frame_ID"])
df["Lane_change"] = df.groupby("Vehicle_ID")["Lane_ID"].diff().fillna(0)
changes = df[df["Lane_change"] != 0]
print(f"    本时段共抓到 {len(changes)} 次车道跳变，涉及 {changes['Vehicle_ID'].nunique()} 辆车")
print("    前 5 条（Lane_ID 是跳变后所在车道）：")
print(changes[["Vehicle_ID", "Frame_ID", "Local_X", "Lane_ID"]].head(5).to_string(index=False))
print()
print(f"    → 玩具数据里只有 1 次换道；真实 15 分钟就有 {len(changes)} 次跳变。")
print("       毕设要做的就是：在这些跳变发生前 1~3 秒，就认出'这车要换道了'。")
print("       （之前用截断版 CSV 数出 1201 次，全量版会更多——这就是为什么要换数据源）")
