# -*- coding: utf-8 -*-
"""
07_exp_b_imbalance.py —— 实验 B：类别不平衡处理对比（12/25）
数据来源：MySQL lanechange 数据库 sample 表
对比方案：
  A 默认阈值 0.5：LR / LR+class_weight / RF / RF+class_weight
  B 阈值调整：训练集内 GroupKFold(5) 折外预测选最优阈值（测试集不参与）
  C 过采样：只对训练集正样本重复抽样到 1:1 和 1:3，阈值 0.5
结果：全部写入 experiment 表（exp_group='expB'，重跑先删该组旧记录）
"""
from nt import replace
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, accuracy_score, confusion_matrix)
from sklearn.utils import resample

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
engine = create_engine(URL.create(
    "mysql+pymysql",
    username=os.environ["DB_USER"], password=os.environ["DB_PASSWORD"],
    host=os.environ["DB_HOST"], port=int(os.environ["DB_PORT"]),
    database=os.environ["DB_NAME"], query={"charset": "utf8mb4"},
))

FEATURES = ["v_vel_mean", "v_vel_std", "v_vel_last", "v_acc_mean", "local_x_last",
            "lat_vel_mean", "lat_vel_last", "space_hdwy_mean", "lane_id"]
SEED = 42

# ---------- 第 1 步：读样本 + 和 06 完全一样的分组划分 ----------
df = pd.read_sql("SELECT period, vehicle_id, label, " + ", ".join(FEATURES) +
                 " FROM sample ORDER BY sample_id", engine)
X = df[FEATURES].to_numpy(dtype=float)
y = df["label"].to_numpy(dtype=int)
groups = df["period"].astype(str) + "|" + df["vehicle_id"].astype(str)

train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))
X_tr, y_tr, g_tr = X[train_idx], y[train_idx], groups.iloc[train_idx]
X_te, y_te = X[test_idx], y[test_idx]
print(f"训练 {len(X_tr):,}（正 {int(y_tr.sum())}）| 测试 {len(X_te):,}（正 {int(y_te.sum())}）")


def make_model(name):
    if name == "LR":
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
    if name == "LR_balanced":
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced"))])
    if name == "RF":
        return RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    if name == "RF_balanced":
        return RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1, class_weight="balanced")


rows = []

def add_row(name, prob, thr, params, runtime_sec):
    """对测试集概率按阈值判决 → 算指标 → 打印并暂存一行（稍后写库）"""
    pred = (prob >= thr).astype(int)
    r = {
        "exp_group": "expB", "exp_variant": name, "threshold_val": thr,
        "model_name": name, "feature_set": "all9", "params": params,
        "test_set": "group_split_20pct_seed42",
        "precision_score": round(precision_score(y_te, pred), 4),
        "recall_score": round(recall_score(y_te, pred), 4),
        "macro_f1": round(f1_score(y_te, pred, average="macro"), 4),
        "roc_auc": round(roc_auc_score(y_te, prob), 4),
        "pr_auc": round(average_precision_score(y_te, prob), 4),
        "runtime_sec": round(runtime_sec, 3),
        "notes": f"07_expB | thr={thr} | acc={accuracy_score(y_te, pred):.4f} | "
                 f"pr_auc={average_precision_score(y_te, prob):.4f} | "
                 f"cm={confusion_matrix(y_te, pred).tolist()}",
    }
    rows.append(r)
    print(f"{name:26s} thr={thr:<5} P={r['precision_score']:.4f} R={r['recall_score']:.4f} "
          f"F1={r['macro_f1']:.4f} AUC={r['roc_auc']:.4f} PR={r['pr_auc']:.4f} "
          f"acc={accuracy_score(y_te, pred):.4f} 用时={r['runtime_sec']}s")


# ---------- 第 2 步：A 组 —— 默认阈值 0.5，原始 vs class_weight ----------
print("\n=== A. 默认阈值 0.5 ===")
for name in ["LR", "LR_balanced", "RF", "RF_balanced"]:
    t0 = time.time()
    m = make_model(name)
    m.fit(X_tr, y_tr)
    prob = m.predict_proba(X_te)[:, 1]
    add_row(name, prob, 0.5, f"class_weight={'balanced' if 'balanced' in name else 'None'}",
            time.time() - t0)


# ---------- 第 3 步：B 组 —— 阈值调整（OOF 选阈值） ----------
print("\n=== B. 阈值调整（训练集内 GroupKFold(5) 折外预测） ===")

# TODO 1：在 0.05~0.95 间以 0.01 步长遍历阈值，返回使 Macro-F1 最大的那个
def best_threshold(prob_oof, y_true):
    best_thr, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        f = f1_score(y_true, (prob_oof >= t).astype(int), average="macro")
        if f > best_f1:
            best_thr, best_f1 = round(float(t), 2), f
    return best_thr


for name in ["LR", "LR_balanced", "RF", "RF_balanced"]:
    t0 = time.time()
    m = make_model(name)
    m.fit(X_tr, y_tr)
    prob_te = m.predict_proba(X_te)[:, 1]
    # 折外预测：每个训练样本的分数都来自没见过它的那折模型（按组切 5 折）
    prob_oof = cross_val_predict(make_model(name), X_tr, y_tr, groups=g_tr,
                                 cv=GroupKFold(n_splits=5), method="predict_proba", n_jobs=-1)[:, 1]
    thr = best_threshold(prob_oof, y_tr)
    add_row(f"{name}_thr{thr}", prob_te, thr,
            f"class_weight={'balanced' if 'balanced' in name else 'None'}, OOF-threshold",
            time.time() - t0)


# ---------- 第 4 步：C 组 —— 只对训练集正样本过采样 ----------
print("\n=== C. 训练集正样本过采样（阈值 0.5） ===")
pos = y_tr == 1
Xp, yp = X_tr[pos], y_tr[pos]
Xn, yn = X_tr[~pos], y_tr[~pos]
for ratio, tag in [(1, "1to1"), (3, "1to3")]:
    n = len(Xn) if ratio == 1 else len(Xn) // 3
    # TODO 2：对正样本有放回抽样到 n 条（resample，random_state=SEED）
    Xp_up, yp_up = resample(Xp,yp,replace=True,n_samples=n,random_state=SEED)
    X_up = np.vstack([Xn, Xp_up])
    y_up = np.concatenate([yn, yp_up])
    print(f"  {tag}: 训练集 {len(X_up):,}（正 {int(y_up.sum())}）")
    for name in ["LR", "RF"]:
        t0 = time.time()
        m = make_model(name)
        m.fit(X_up, y_up)
        prob = m.predict_proba(X_te)[:, 1]
        add_row(f"{name}_oversample_{tag}", prob, 0.5, f"oversample={tag}", time.time() - t0)


# ---------- 第 5 步：写回 MySQL experiment 表 ----------
res = pd.DataFrame(rows)
res.insert(0, "exp_time", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
with engine.begin() as conn:
    conn.execute(text("DELETE FROM experiment WHERE exp_group='expB'"))
# TODO 3：把 res 追加写入 experiment 表（index=False）
res.to_sql("experiment", engine, if_exists="append", index = False)

print("\n=== experiment 表（应 14 行：2 基线 + 12 实验 B） ===")
with engine.connect() as conn:
    for row in conn.execute(text("SELECT exp_id, exp_group, model_name, precision_score, recall_score, macro_f1, roc_auc, pr_auc FROM experiment ORDER BY exp_id")):
        print("  ", tuple(row))