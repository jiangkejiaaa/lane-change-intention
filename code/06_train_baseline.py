# -*- coding: utf-8 -*-
"""
06_train_baseline.py —— 基线模型：逻辑回归 vs 随机森林（12/25 里程碑⑥）
数据来源：MySQL lanechange 数据库的 sample 表（11,270 条，9 个特征 + label）
          —— 从这一步起不再读 txt/CSV，全部从数据库取数
划分：按 (period, vehicle_id) 分组，GroupShuffleSplit 20% 测试，random_state=42
输出：每个模型一行写回 MySQL 的 experiment 表；控制台打印指标
运行：在项目根目录执行  python code\06_train_baseline.py（几秒钟）
"""
import os
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score,
                             accuracy_score, confusion_matrix)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
load_dotenv(ROOT / ".env")
engine = create_engine(URL.create(
    "mysql+pymysql",
    username=os.environ["DB_USER"], password=os.environ["DB_PASSWORD"],
    host=os.environ["DB_HOST"], port=int(os.environ["DB_PORT"]),
    database=os.environ["DB_NAME"], query={"charset": "utf8mb4"},
))

FEATURES = ["v_vel_mean", "v_vel_std", "v_vel_last", "v_acc_mean", "local_x_last",
            "lat_vel_mean", "lat_vel_last", "space_hdwy_mean", "lane_id"]

# ---------- 第 1 步：从 MySQL 的 sample 表读样本 ----------
# TODO 1：写一条 SQL，取出 label + 9 个特征（列名用 FEATURES 拼或直接列全）
SQL = "SELECT label, period, vehicle_id, " + ", ".join(FEATURES) + " FROM sample"
df = pd.read_sql(SQL, engine)
print(f"从 MySQL sample 表读入：{len(df):,} 行 | 正样本 {int(df['label'].sum())} 条")

X = df[FEATURES].to_numpy(dtype=float)
y = df["label"].to_numpy(dtype=int)
groups = df["period"].astype(str) + "|" + df["vehicle_id"].astype(str)   # 复合键：时段|车号

# ---------- 第 2 步：按 (period, vehicle_id) 分组划分 ----------
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
# TODO 2：传入 X、y、groups 三样，得到训练/测试的行号
train_idx, test_idx = next(gss.split(X , y , groups))
print(f"训练集 {len(train_idx):,} 行（正 {int(y[train_idx].sum())}）| 测试集 {len(test_idx):,} 行（正 {int(y[test_idx].sum())}）")
print(f"训练组 {groups.iloc[train_idx].nunique()} | 测试组 {groups.iloc[test_idx].nunique()} | 两组交集 {len(set(groups.iloc[train_idx]) & set(groups.iloc[test_idx]))}")

# ---------- 第 3 步：两个基线模型 ----------
models = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),      # 逻辑回归对特征量纲敏感，先标准化
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ]),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
}

# 清掉上一次的 baseline 记录（保证脚本可反复运行、不重复累积）
with engine.begin() as conn:
    conn.execute(text("DELETE FROM experiment WHERE exp_group='baseline'"))

rows = []
for name, model in models.items():
    t0 = time.time()
    # TODO 3：用训练集训练；再拿测试集算“换道概率”（正类概率那一列）
    model.fit(X[train_idx],y[train_idx])
    fit_sec = time.time() - t0
    prob = model.predict_proba(X[test_idx])[:,1]
    pred = (prob >= 0.5).astype(int)        # 默认阈值 0.5 → 0/1 硬判决

    row = {
        "exp_group": "baseline",
        "exp_variant": name,
        "threshold_val": 0.5,
        "model_name": name,
        "feature_set": "all9",
        "params": "pipeline: StandardScaler + LogisticRegression(max_iter=1000, C=1.0)" if name == "LogisticRegression"
                  else "RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42)",
        "test_set": "group_split_20pct_seed42",
        "precision_score": round(precision_score(y[test_idx], pred), 4),
        "recall_score": round(recall_score(y[test_idx], pred), 4),
        "macro_f1": round(f1_score(y[test_idx], pred, average="macro"), 4),
        "roc_auc": round(roc_auc_score(y[test_idx], prob), 4),
        "pr_auc": round(average_precision_score(y[test_idx], prob), 4),
        "runtime_sec": round(time.time() - t0, 3),
        "notes": "06_baseline | " + str(confusion_matrix(y[test_idx], pred).tolist()),
    }
    rows.append(row)
    print(f"\n[{name}] precision={row['precision_score']} recall={row['recall_score']} "
          f"macro_f1={row['macro_f1']} roc_auc={row['roc_auc']} pr_auc={row['pr_auc']} "
          f"acc={accuracy_score(y[test_idx], pred):.4f} 用时={row['runtime_sec']}s")
    print("  混淆矩阵 [[TN, FP], [FN, TP]]:", confusion_matrix(y[test_idx], pred).tolist())

# ---------- 第 4 步：结果写回 MySQL 的 experiment 表 ----------
res = pd.DataFrame(rows)
res.insert(0, "exp_time", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
# TODO 4：把 res 追加写入 experiment 表（index=False）
res.to_sql("experiment", engine, if_exists="append", index=False)

print("\n=== experiment 表内容 ===")
with engine.connect() as conn:
    for row in conn.execute(text("SELECT exp_id, exp_time, model_name, precision_score, recall_score, macro_f1, roc_auc, pr_auc, runtime_sec FROM experiment")):
        print("  ", tuple(row))