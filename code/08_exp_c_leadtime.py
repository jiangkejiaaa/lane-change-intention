# -*- coding: utf-8 -*-
"""
08_exp_c_leadtime.py —— 实验 C：提前预警时间对比（12/25）
对比 H = 5 / 10 / 15 / 20 帧（0.5 / 1.0 / 1.5 / 2.0 秒）提前量的预测性能
数据来源：MySQL lanechange 数据库的 trajectory 表（410 万行）+ lane_change_event 表（1670 个事件）
        —— 注意：sample 表只有 H=20 的样本，所以实验 C 要从 trajectory 重新构造样本
构造规则（和 04_build_samples.py 完全一致，只是把 H 换成变量）：
  正样本：锚点 t = 事件帧 F − H，窗口 [t−19, t]（过去 2 秒），label=1
  负样本：随机车辆 + 随机锚点 [first+19, last−H]，清场区间 [t−19, t+H] 内无换道，1 正 : 6 负
  所有 H 用同一个随机种子 42 —— H=20 时样本集与 04/06 的 11,270 条逐位一致（对账锚点）
结果：16 行写入 experiment 表（exp_group='expC'，重跑先删该组旧记录）
运行：python code\08_exp_c_leadtime.py（约 1~2 分钟，其中从 MySQL 读 410 万行约 30 秒）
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

W = 20             # 观察窗口（帧）：过去 2 秒（固定不变）
NEG_PER_POS = 6
SEED = 42
FEATURES = ["v_vel_mean", "v_vel_std", "v_vel_last", "v_acc_mean", "local_x_last",
            "lat_vel_mean", "lat_vel_last", "space_hdwy_mean", "lane_id"]

t_start = time.time()
print("从 MySQL 读取 trajectory 与 lane_change_event ...", flush=True)
data = pd.read_sql(
    "SELECT period, vehicle_id, frame_id, local_x, v_vel, v_acc, lane_id, space_hdwy "
    "FROM trajectory ORDER BY period, vehicle_id, frame_id", engine)
print(f"  trajectory：{len(data):,} 行  ({time.time() - t_start:.1f}s)", flush=True)
events = pd.read_sql("SELECT period, vehicle_id, frame_id, direction FROM lane_change_event", engine)
print(f"  events：{len(events)} 个", flush=True)

groups = {}
for (p, v), g in data.groupby(["period", "vehicle_id"], sort=False):
    groups[(p, v)] = g.reset_index(drop=True)
event_frames = events.groupby(["period", "vehicle_id"])["frame_id"].apply(
    lambda s: np.sort(s.to_numpy())).to_dict()


def make_window(g, t):
    win = g[(g["frame_id"] >= t - W + 1) & (g["frame_id"] <= t)]
    if len(win) != W:
        return None
    if int(win["frame_id"].iloc[-1]) - int(win["frame_id"].iloc[0]) != W - 1:
        return None
    return win


def window_features(win):
    lat = win["local_x"].to_numpy(dtype=float)
    lat_vel = np.diff(lat) / 0.1
    return {
        "v_vel_mean": float(win["v_vel"].mean()),
        "v_vel_std": float(win["v_vel"].std()),
        "v_vel_last": float(win["v_vel"].iloc[-1]),
        "v_acc_mean": float(win["v_acc"].mean()),
        "local_x_last": float(lat[-1]),
        "lat_vel_mean": float(lat_vel.mean()),
        "lat_vel_last": float(lat_vel[-1]),
        "space_hdwy_mean": float(win["space_hdwy"].mean()),
        "lane_id": int(win["lane_id"].iloc[-1]),
    }


def build_samples(H):
    """按提前量 H 构造样本集（正样本锚点 = F − H；负样本清场区间 [t−W+1, t+H]）"""
    pos = []
    skipped = 0
    for e in events.itertuples(index=False):
        key = (e.period, e.vehicle_id)
        # TODO 1：锚点 = 事件帧 − H（提前 H 帧看）
        t = int(e.frame_id) - H
        win = make_window(groups[key], t)
        if win is None:
            skipped += 1
            continue
        pos.append({"period": key[0], "vehicle_id": int(e.vehicle_id), "anchor_frame": t,
                    "label": 1, "direction": e.direction, **window_features(win)})

    rng = np.random.default_rng(SEED)   # 所有 H 同一个种子（H=20 可复现 04/06）
    keys = sorted(groups.keys())
    neg_target = NEG_PER_POS * len(pos)
    negs, attempts = [], 0
    while len(negs) < neg_target:
        attempts += 1
        key = keys[int(rng.integers(len(keys)))]
        g = groups[key]
        first, last = int(g["frame_id"].iloc[0]), int(g["frame_id"].iloc[-1])
        lo = first + W - 1
        # TODO 2：未来要能看满 H 帧 → hi = last − H
        hi = last - H
        if hi < lo:
            continue
        t = int(rng.integers(lo, hi + 1))
        win = make_window(g, t)
        if win is None:
            continue
        fut = event_frames.get(key)
        # TODO 3：清场规则——[t−W+1, t+H] 内无换道才算干净负样本
        if fut is not None and np.any((fut >= t - W + 1) & (fut <= t + H)):
            continue
        negs.append({"period": key[0], "vehicle_id": int(key[1]), "anchor_frame": t,
                     "label": 0, "direction": "none", **window_features(win)})

    cols = ["period", "vehicle_id", "anchor_frame", "label", "direction"] + FEATURES
    df = pd.concat([pd.DataFrame(pos), pd.DataFrame(negs)], ignore_index=True)[cols]
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)   # 和 04 相同的打乱
    return df, len(pos), skipped, len(negs), attempts


def make_model(name):
    if name == "LR":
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
for H in [5, 10, 15, 20]:
    df, n_pos, skipped, n_neg, attempts = build_samples(H)
    print(f"\n=== H={H} 帧（{H/10:.1f} 秒）| 样本 {len(df):,} 条：正 {n_pos}（跳过 {skipped}）负 {n_neg}（尝试 {attempts}）===", flush=True)
    X = df[FEATURES].to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=int)
    gkey = df["period"].astype(str) + "|" + df["vehicle_id"].astype(str)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, gkey))
    X_tr, y_tr, g_tr = X[tr], y[tr], gkey.iloc[tr]
    X_te, y_te = X[te], y[te]
    print(f"  训练 {len(tr):,}（正 {int(y_tr.sum())}）| 测试 {len(te):,}（正 {int(y_te.sum())}）", flush=True)

    for name in ["LR", "RF"]:
        t0 = time.time()
        m = make_model(name)
        m.fit(X_tr, y_tr)
        prob = m.predict_proba(X_te)[:, 1]

        # 默认阈值 0.5
        pred = (prob >= 0.5).astype(int)
        r = {"exp_group": "expC", "exp_variant": f"{name}_H{H}", "threshold_val": 0.5,
             "model_name": f"{name}_H{H}", "feature_set": "all9", "params": f"H={H}",
             "test_set": "group_split_20pct_seed42",
             "precision_score": round(precision_score(y_te, pred), 4),
             "recall_score": round(recall_score(y_te, pred), 4),
             "macro_f1": round(f1_score(y_te, pred, average="macro"), 4),
             "roc_auc": round(roc_auc_score(y_te, prob), 4),
             "pr_auc": round(average_precision_score(y_te, prob), 4),
             "runtime_sec": round(time.time() - t0, 3),
             "notes": f"08_expC | H={H} | thr=0.5 | acc={accuracy_score(y_te, pred):.4f} | cm={confusion_matrix(y_te, pred).tolist()}"}
        rows.append(r)
        print(f"  {name} @0.5 : P={r['precision_score']:.4f} R={r['recall_score']:.4f} F1={r['macro_f1']:.4f} AUC={r['roc_auc']:.4f} PR={r['pr_auc']:.4f}", flush=True)

        # 阈值调整：训练集内 GroupKFold(5) 折外预测选阈值
        prob_oof = cross_val_predict(make_model(name), X_tr, y_tr, groups=g_tr,
                                     cv=GroupKFold(n_splits=5), method="predict_proba", n_jobs=-1)[:, 1]
        # TODO 4：调用 choose_threshold 选阈值
        thr = choose_threshold(prob_oof, y_tr)
        pred = (prob >= thr).astype(int)
        r = {"exp_group": "expC", "exp_variant": f"{name}_H{H}_thr{thr}", "threshold_val": thr,
             "model_name": f"{name}_H{H}_thr{thr}", "feature_set": "all9", "params": f"H={H}",
             "test_set": "group_split_20pct_seed42",
             "precision_score": round(precision_score(y_te, pred), 4),
             "recall_score": round(recall_score(y_te, pred), 4),
             "macro_f1": round(f1_score(y_te, pred, average="macro"), 4),
             "roc_auc": round(roc_auc_score(y_te, prob), 4),
             "pr_auc": round(average_precision_score(y_te, prob), 4),
             "runtime_sec": round(time.time() - t0, 3),
             "notes": f"08_expC | H={H} | thr={thr} | acc={accuracy_score(y_te, pred):.4f} | cm={confusion_matrix(y_te, pred).tolist()}"}
        rows.append(r)
        print(f"  {name} @{thr} (OOF) : P={r['precision_score']:.4f} R={r['recall_score']:.4f} F1={r['macro_f1']:.4f} AUC={r['roc_auc']:.4f} PR={r['pr_auc']:.4f}  [{time.time()-t0:.1f}s]", flush=True)

# ---------- 写回 experiment 表 ----------
res = pd.DataFrame(rows)
res.insert(0, "exp_time", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
with engine.begin() as conn:
    conn.execute(text("DELETE FROM experiment WHERE exp_group='expC'"))
# TODO 5：把 res 追加写入 experiment 表（用 engine，不是 with 块里的 conn——那个已关闭）
res.to_sql("experiment", engine, if_exists="append", index=False)

print("\n=== experiment 表：expC 组（应 16 行）===")
with engine.connect() as conn:
    for row in conn.execute(text("SELECT exp_id, exp_variant, threshold_val, macro_f1, recall_score, precision_score FROM experiment WHERE exp_group='expC' ORDER BY exp_id")):
        print("  ", tuple(row))
print(f"\n总用时 {time.time() - t_start:.1f}s")