# -*- coding: utf-8 -*-
"""
09_exp_d_ablation.py —— 实验 D：特征消融（12/26）
数据来源：MySQL lanechange 数据库 sample 表（11,270 条，与 06 相同的分组划分）
三组特征（看哪些特征真正在出力）：
  speed4      仅纵向动力学：v_vel_mean / v_vel_std / v_vel_last / v_acc_mean
  speed_lat7   + 横向运动：local_x_last / lat_vel_mean / lat_vel_last
  all9         + 车头间距/车道：space_hdwy_mean / lane_id（= 06/07/08 的全特征）
每个特征集 × LR / RF × 两种阈值（0.5 默认 + 训练集内 GroupKFold(5) OOF 选最优）= 12 行
结果写入 experiment 表（exp_group='expD'，重跑先删该组旧记录）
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
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_predict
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

# ---------- 第 1 步：三组特征集 ----------
# TODO 1：把三组特征集写全（从左到右，越加越多；用切片 FEATURES[:4] / [:7] / FEATURES）
FEATURE_SETS = {
    "speed4": FEATURES[:4],        # 仅纵向：前 4 个
    "speed_lat7": FEATURES[:7],    # + 横向运动：前 7 个
    "all9": FEATURES,      # + 车头间距/车道：全 9 个
}

# ---------- 第 2 步：读样本 + 和 06 完全一样的分组划分 ----------
df = pd.read_sql("SELECT period, vehicle_id, label, " + ", ".join(FEATURES) +
                 " FROM sample ORDER BY sample_id", engine)
y = df["label"].to_numpy(dtype=int)
groups = df["period"].astype(str) + "|" + df["vehicle_id"].astype(str)
train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                          .split(df[FEATURES].to_numpy(float), y, groups))
y_tr, y_te, g_tr = y[train_idx], y[test_idx], groups.iloc[train_idx]
print(f"训练 {len(train_idx):,}（正 {int(y_tr.sum())}）| 测试 {len(test_idx):,}（正 {int(y_te.sum())}）")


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
for fs_name, cols in FEATURE_SETS.items():
    # TODO 2：按当前特征集取出 X，切成训练/测试
    X = df[cols].to_numpy(dtype=float)
    X_tr, X_te = X[train_idx], X[test_idx]
    for mn in ["LR", "RF"]:
        t0 = time.time()
        m = make_model(mn)
        m.fit(X_tr, y_tr)
        prob = m.predict_proba(X_te)[:, 1]

        # 默认阈值 0.5
        pred = (prob >= 0.5).astype(int)
        r = {"exp_group": "expD", "exp_variant": f"{fs_name}_{mn}", "threshold_val": 0.5,
             "model_name": f"{fs_name}_{mn}", "feature_set": fs_name, "params": f"features={len(cols)}",
             "test_set": "group_split_20pct_seed42",
             "precision_score": round(precision_score(y_te, pred), 4),
             "recall_score": round(recall_score(y_te, pred), 4),
             "macro_f1": round(f1_score(y_te, pred, average="macro"), 4),
             "roc_auc": round(roc_auc_score(y_te, prob), 4),
             "pr_auc": round(average_precision_score(y_te, prob), 4),
             "runtime_sec": round(time.time() - t0, 3),
             "notes": f"09_expD | {fs_name} ({len(cols)} feats) | thr=0.5 | acc={accuracy_score(y_te, pred):.4f} | cm={confusion_matrix(y_te, pred).tolist()}"}
        rows.append(r)
        print(f"{fs_name:11s} {mn} @0.5  : P={r['precision_score']:.4f} R={r['recall_score']:.4f} F1={r['macro_f1']:.4f} AUC={r['roc_auc']:.4f} PR={r['pr_auc']:.4f}", flush=True)

        # 阈值调整：训练集内 GroupKFold(5) 折外预测选阈值
        prob_oof = cross_val_predict(make_model(mn), X_tr, y_tr, groups=g_tr,
                                     cv=GroupKFold(n_splits=5), method="predict_proba", n_jobs=-1)[:, 1]
        # TODO 3：调用 choose_threshold 选阈值（用折外预测，不是测试集）
        thr = choose_threshold(prob_oof, y_tr)
        pred = (prob >= thr).astype(int)
        r = {"exp_group": "expD", "exp_variant": f"{fs_name}_{mn}_thr{thr}", "threshold_val": thr,
             "model_name": f"{fs_name}_{mn}_thr{thr}", "feature_set": fs_name, "params": f"features={len(cols)}",
             "test_set": "group_split_20pct_seed42",
             "precision_score": round(precision_score(y_te, pred), 4),
             "recall_score": round(recall_score(y_te, pred), 4),
             "macro_f1": round(f1_score(y_te, pred, average="macro"), 4),
             "roc_auc": round(roc_auc_score(y_te, prob), 4),
             "pr_auc": round(average_precision_score(y_te, prob), 4),
             "runtime_sec": round(time.time() - t0, 3),
             "notes": f"09_expD | {fs_name} ({len(cols)} feats) | thr={thr} | acc={accuracy_score(y_te, pred):.4f} | cm={confusion_matrix(y_te, pred).tolist()}"}
        rows.append(r)
        print(f"{fs_name:11s} {mn} @{thr:<4} : P={r['precision_score']:.4f} R={r['recall_score']:.4f} F1={r['macro_f1']:.4f} AUC={r['roc_auc']:.4f} PR={r['pr_auc']:.4f}  [{time.time()-t0:.1f}s]", flush=True)

# ---------- 第 3 步：写回 experiment 表 ----------
res = pd.DataFrame(rows)
res.insert(0, "exp_time", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
with engine.begin() as conn:
    conn.execute(text("DELETE FROM experiment WHERE exp_group='expD'"))
# TODO 4：把 res 追加写入 experiment 表（注意：用 engine，不是 with 块里的 conn）
res.to_sql("experiment", engine, if_exists="append", index=False)

print("\n=== experiment 表：expD 组（应 12 行）===")
with engine.connect() as conn:
    for row in conn.execute(text("SELECT exp_id, exp_variant, threshold_val, macro_f1, recall_score, precision_score FROM experiment WHERE exp_group='expD' ORDER BY exp_id")):
        print("  ", tuple(row))