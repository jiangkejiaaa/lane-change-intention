# -*- coding: utf-8 -*-
"""
10_exp_e_crossperiod.py —— 实验 E：跨时段泛化（12/26）
数据来源：MySQL lanechange 数据库 sample 表（11,270 条）
划分方式：按时段划分 —— 时段 1+2 训练 → 时段 3 测试
        时段 3 是"未来"数据，模型从未见过（时间外推），检验模型是否真的学会规律
模型：LR / RF；每个模型两种阈值（0.5 默认 + 训练集内 GroupKFold(5) OOF 选最优）
结果：4 行写入 experiment 表（exp_group='expE'，重跑先删该组旧记录）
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
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, accuracy_score, confusion_matrix)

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
TEST_PERIOD = "0820am-0835am"      # 最后一个时段：当作"未来"

# ---------- 第 1 步：读样本 + 按 period 划分训练/测试 ----------
df = pd.read_sql("SELECT period, vehicle_id, label, " + ", ".join(FEATURES) +
                 " FROM sample ORDER BY sample_id", engine)
X = df[FEATURES].to_numpy(dtype=float)
y = df["label"].to_numpy(dtype=int)
period = df["period"].astype(str)

# TODO 1：训练 = 不是最后一个时段；测试 = 最后一个时段（两个布尔条件）
train_mask = period != TEST_PERIOD
test_mask = period == TEST_PERIOD
X_tr, y_tr = X[train_mask], y[train_mask]
X_te, y_te = X[test_mask], y[test_mask]
g_tr = period[train_mask] + "|" + df.loc[train_mask, "vehicle_id"].astype(str)
print(f"训练 {len(X_tr):,}（正 {int(y_tr.sum())}）| 测试 {len(X_te):,}（正 {int(y_te.sum())}）")
print("训练时段：", period[train_mask].value_counts().to_dict())


def make_model(mn):
    if mn == "LR":
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
    return RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)


def choose_threshold(prob_oof, y_true):
    best_thr, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        f = f1_score(y_true, (prob_oof >= t).astype(int), average="macro")
        if f > best_f1:
            best_thr, best_f1 = round(float(t), 2), f
    return best_thr


rows = []
for mn in ["LR", "RF"]:
    t0 = time.time()
    m = make_model(mn)
    m.fit(X_tr, y_tr)
    prob = m.predict_proba(X_te)[:, 1]

    # 默认阈值 0.5
    pred = (prob >= 0.5).astype(int)
    r = {"exp_group": "expE", "exp_variant": f"{mn}_cross_period", "threshold_val": 0.5,
         "model_name": f"{mn}_cross_period", "feature_set": "all9", "params": "train=period1+2,test=period3",
         "test_set": "period_holdout_0820am-0835am",
         "precision_score": round(precision_score(y_te, pred), 4),
         "recall_score": round(recall_score(y_te, pred), 4),
         "macro_f1": round(f1_score(y_te, pred, average="macro"), 4),
         "roc_auc": round(roc_auc_score(y_te, prob), 4),
         "pr_auc": round(average_precision_score(y_te, prob), 4),
         "runtime_sec": round(time.time() - t0, 3),
         "notes": f"10_expE | cross-period | thr=0.5 | acc={accuracy_score(y_te, pred):.4f} | cm={confusion_matrix(y_te, pred).tolist()}"}
    rows.append(r)
    print(f"{mn} @0.5  : P={r['precision_score']:.4f} R={r['recall_score']:.4f} F1={r['macro_f1']:.4f} AUC={r['roc_auc']:.4f} PR={r['pr_auc']:.4f}", flush=True)

    # 阈值调整：训练集内按组 GroupKFold(5) 折外预测选阈值
    prob_oof = cross_val_predict(make_model(mn), X_tr, y_tr, groups=g_tr,
                                 cv=GroupKFold(n_splits=5), method="predict_proba", n_jobs=-1)[:, 1]
    # TODO 2：调用 choose_threshold 选阈值
    thr = choose_threshold(prob_oof, y_tr)
    pred = (prob >= thr).astype(int)
    r = {"exp_group": "expE", "exp_variant": f"{mn}_cross_period_thr{thr}", "threshold_val": thr,
         "model_name": f"{mn}_cross_period_thr{thr}", "feature_set": "all9", "params": "train=period1+2,test=period3",
         "test_set": "period_holdout_0820am-0835am",
         "precision_score": round(precision_score(y_te, pred), 4),
         "recall_score": round(recall_score(y_te, pred), 4),
         "macro_f1": round(f1_score(y_te, pred, average="macro"), 4),
         "roc_auc": round(roc_auc_score(y_te, prob), 4),
         "pr_auc": round(average_precision_score(y_te, prob), 4),
         "runtime_sec": round(time.time() - t0, 3),
         "notes": f"10_expE | cross-period | thr={thr} | acc={accuracy_score(y_te, pred):.4f} | cm={confusion_matrix(y_te, pred).tolist()}"}
    rows.append(r)
    print(f"{mn} @{thr} (OOF) : P={r['precision_score']:.4f} R={r['recall_score']:.4f} F1={r['macro_f1']:.4f} AUC={r['roc_auc']:.4f} PR={r['pr_auc']:.4f}  [{time.time()-t0:.1f}s]", flush=True)

# ---------- 第 3 步：写回 experiment 表 ----------
res = pd.DataFrame(rows)
res.insert(0, "exp_time", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
with engine.begin() as conn:
    conn.execute(text("DELETE FROM experiment WHERE exp_group='expE'"))
# TODO 3：把 res 追加写入 experiment 表（用 engine，不是 conn）
res.to_sql("experiment", engine, if_exists="append", index=False)

print("\n=== experiment 表：expE 组（应 4 行）===")
with engine.connect() as conn:
    for row in conn.execute(text("SELECT exp_id, exp_variant, threshold_val, macro_f1, recall_score, precision_score FROM experiment WHERE exp_group='expE' ORDER BY exp_id")):
        print("  ", tuple(row))