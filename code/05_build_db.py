# -*- coding: utf-8 -*-
"""
05_build_db.py —— 建立 MySQL 数据库 lanechange 并导入数据（12/25 里程碑⑤'，MySQL 版）

前提（已由 root 一次性完成）：
  1. 已创建数据库 lanechange（utf8mb4）和账号 lane_user
  2. lane_user 被授予 lanechange.* 的权限 + 全局 FILE 权限
     （MySQL 规定：CREATE TABLE ... DATA DIRECTORY 需要 FILE 权限）
  3. my.ini 的 [mysqld] 已设置 innodb_directories = D:/MySQLData 并已重启服务

本脚本做的事（可反复运行：先删表再重建）：
  5 张表，数据文件落在 D:/MySQLData/lanechange（DATA DIRECTORY 表选项）
    period             3 行
    trajectory         4,098,933 行（复合主键 period + vehicle_id + frame_id）
    lane_change_event  1,670 行（外键 → trajectory）
    sample             11,270 行（外键 → trajectory）
    experiment         0 行（留给后续模型实验记录）

运行：在项目根目录执行  python code\05_build_db.py（约 1~3 分钟）
"""
import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

t0 = time.time()
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

load_dotenv(ROOT / ".env")


def env(key, default=None):
    val = os.environ.get(key, default)
    if val is None:
        raise SystemExit(f"缺少环境变量 {key}，请检查 .env")
    return val


# 用 URL.create 而不是字符串拼接：密码里可能有 @ 等特殊字符，拼接会把 URL 解析坏
url = URL.create(
    "mysql+pymysql",
    username=env("DB_USER"),
    password=env("DB_PASSWORD"),
    host=env("DB_HOST", "127.0.0.1"),
    port=int(env("DB_PORT", "3306")),
    database=env("DB_NAME"),
    query={"charset": "utf8mb4"},
)
engine = create_engine(url, pool_pre_ping=True)

DATA_DIR = env("DB_DATA_DIR", "D:/MySQLData/lanechange")
DD_OPT = f"DATA DIRECTORY = '{DATA_DIR}'"

FULL = ["Vehicle_ID", "Frame_ID", "Total_Frames", "Global_Time",
        "Local_X", "Local_Y", "Global_X", "Global_Y",
        "v_Length", "v_Width", "v_Class", "v_Vel", "v_Acc",
        "Lane_ID", "Preceeding", "Following", "Space_Hdwy", "Time_Hdwy"]
USE = ["Vehicle_ID", "Frame_ID", "Global_Time", "Local_X", "Local_Y",
       "v_Vel", "v_Acc", "Lane_ID", "Space_Hdwy"]
RENAME = {"Vehicle_ID": "vehicle_id", "Frame_ID": "frame_id", "Global_Time": "global_time",
          "Local_X": "local_x", "Local_Y": "local_y", "v_Vel": "v_vel",
          "v_Acc": "v_acc", "Lane_ID": "lane_id", "Space_Hdwy": "space_hdwy"}

# ---------- 第 1 步：重建表（先删后建，脚本 = 数据库的"源代码"） ----------
with engine.begin() as conn:
    conn.execute(text("SET FOREIGN_KEY_CHECKS = 0"))
    for t in ["sample", "lane_change_event", "trajectory", "period", "experiment"]:
        conn.execute(text(f"DROP TABLE IF EXISTS {t}"))
    conn.execute(text("SET FOREIGN_KEY_CHECKS = 1"))

DDL = [
    f"""
CREATE TABLE period (
    period     VARCHAR(20) NOT NULL,
    start_time VARCHAR(10) NOT NULL,
    end_time   VARCHAR(10) NOT NULL,
    PRIMARY KEY (period)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 {DD_OPT}
""",
    # TODO 1：trajectory 的复合主键（period, vehicle_id, frame_id）
    f"""
CREATE TABLE trajectory (
    period      VARCHAR(20) NOT NULL,
    vehicle_id  INT NOT NULL,
    frame_id    INT NOT NULL,
    global_time BIGINT,
    local_x     DOUBLE,
    local_y     DOUBLE,
    v_vel       DOUBLE,
    v_acc       DOUBLE,
    lane_id     INT,
    space_hdwy  DOUBLE,
    PRIMARY KEY (period, vehicle_id, frame_id),
    CONSTRAINT fk_traj_period FOREIGN KEY (period) REFERENCES period(period)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 {DD_OPT}
""",
    # TODO 2：事件表外键 → trajectory(period, vehicle_id, frame_id)
    f"""
CREATE TABLE lane_change_event (
    event_id    INT AUTO_INCREMENT PRIMARY KEY,
    period      VARCHAR(20) NOT NULL,
    vehicle_id  INT NOT NULL,
    frame_id    INT NOT NULL,
    global_time BIGINT,
    from_lane   INT NOT NULL,
    to_lane     INT NOT NULL,
    direction   VARCHAR(10) NOT NULL,
    local_x     DOUBLE,
    local_y     DOUBLE,
    v_vel       DOUBLE,
    INDEX idx_event_period (period),
    INDEX idx_event_direction (direction),
    INDEX idx_event_traj (period, vehicle_id, frame_id),
    CONSTRAINT fk_event_traj FOREIGN KEY (period, vehicle_id, frame_id)
        REFERENCES trajectory(period, vehicle_id, frame_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 {DD_OPT}
""",
    # TODO 2'：样本表外键 → trajectory(period, vehicle_id, anchor_frame → frame_id)
    f"""
CREATE TABLE sample (
    sample_id       INT AUTO_INCREMENT PRIMARY KEY,
    period          VARCHAR(20) NOT NULL,
    vehicle_id      INT NOT NULL,
    anchor_frame    INT NOT NULL,
    label           TINYINT NOT NULL,
    direction       VARCHAR(10),
    v_vel_mean      DOUBLE,
    v_vel_std       DOUBLE,
    v_vel_last      DOUBLE,
    v_acc_mean      DOUBLE,
    local_x_last    DOUBLE,
    lat_vel_mean    DOUBLE,
    lat_vel_last    DOUBLE,
    space_hdwy_mean DOUBLE,
    lane_id         INT,
    INDEX idx_sample_label (label),
    INDEX idx_sample_vehicle (period, vehicle_id),
    INDEX idx_sample_traj (period, vehicle_id, anchor_frame),
    CONSTRAINT fk_sample_traj FOREIGN KEY (period, vehicle_id, anchor_frame)
        REFERENCES trajectory(period, vehicle_id, frame_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 {DD_OPT}
""",
    f"""
CREATE TABLE experiment (
    exp_id          INT AUTO_INCREMENT PRIMARY KEY,
    exp_group       VARCHAR(20) NOT NULL DEFAULT 'unknown',
    exp_variant     VARCHAR(60) NULL,
    threshold_val   DOUBLE NULL,
    exp_time        DATETIME NOT NULL,
    model_name      VARCHAR(50) NOT NULL,
    feature_set     VARCHAR(100),
    params          VARCHAR(255),
    test_set        VARCHAR(50),
    precision_score DOUBLE,
    recall_score    DOUBLE,
    macro_f1        DOUBLE,
    roc_auc         DOUBLE,
    pr_auc          DOUBLE,
    runtime_sec     DOUBLE,
    notes           VARCHAR(255),
    INDEX idx_exp_group (exp_group),
    INDEX idx_exp_variant (exp_variant)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 {DD_OPT}
""",
]

for stmt in DDL:
    with engine.begin() as conn:
        conn.execute(text(stmt))
print(f"五张表建好（数据目录 {DATA_DIR}）  {time.time() - t0:.1f}s", flush=True)

# ---------- 第 2 步：时段维表 ----------
with engine.begin() as conn:
    conn.execute(text("INSERT INTO period (period, start_time, end_time) VALUES "
                      "('0750am-0805am','07:50','08:05'),"
                      "('0805am-0820am','08:05','08:20'),"
                      "('0820am-0835am','08:20','08:35')"))
print("period：3 行", flush=True)

# ---------- 第 3 步：轨迹明细表（410 万行） ----------
TRAJ_COLS = ["period", "vehicle_id", "frame_id", "global_time", "local_x",
             "local_y", "v_vel", "v_acc", "lane_id", "space_hdwy"]
for f in sorted(RAW.rglob("*.txt")):
    period = f.parent.name
    df = pd.read_csv(f, sep=r"\s+", header=None, names=FULL, usecols=USE)
    df["period"] = period
    df = df.rename(columns=RENAME)[TRAJ_COLS]
    # TODO 3：批量写入 trajectory（一次 2 万行，method='multi' 快很多）
    df.to_sql("trajectory", engine, if_exists="append", index=False,
              chunksize=20000, method="multi")
    print(f"  trajectory ← {period}: {len(df):,} 行  ({time.time() - t0:.1f}s)", flush=True)

# ---------- 第 4 步：换道事件表（1670 行） ----------
EVENT_COLS = ["period", "vehicle_id", "frame_id", "global_time",
              "from_lane", "to_lane", "direction", "local_x", "local_y", "v_vel"]
ev = pd.read_csv(ROOT / "data" / "lane_changes_filtered.csv").rename(columns=RENAME)[EVENT_COLS]
ev.to_sql("lane_change_event", engine, if_exists="append", index=False)
print(f"lane_change_event：{len(ev):,} 行", flush=True)

# ---------- 第 5 步：样本表（11270 行） ----------
SAMPLE_COLS = ["period", "vehicle_id", "anchor_frame", "label", "direction",
               "v_vel_mean", "v_vel_std", "v_vel_last", "v_acc_mean", "local_x_last",
               "lat_vel_mean", "lat_vel_last", "space_hdwy_mean", "lane_id"]
sm = pd.read_csv(ROOT / "data" / "lane_samples.csv").rename(columns=RENAME)[SAMPLE_COLS]
sm.to_sql("sample", engine, if_exists="append", index=False)
print(f"sample：{len(sm):,} 行", flush=True)

# ---------- 第 6 步：验收 ----------
print("=" * 60)
with engine.connect() as conn:
    print("各表行数：")
    for t in ["period", "trajectory", "lane_change_event", "sample", "experiment"]:
        n = conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar()
        print(f"  {t:20s} {n:>10,} 行")

    print("各时段换道事件：")
    for row in conn.execute(text("SELECT period, COUNT(*) FROM lane_change_event GROUP BY period ORDER BY period")):
        print("  ", tuple(row))

    print("样本正负比例：")
    for row in conn.execute(text("SELECT label, COUNT(*) FROM sample GROUP BY label")):
        print("  ", tuple(row))

    n_join = conn.execute(text("""
        SELECT COUNT(*) FROM sample s
        JOIN lane_change_event e
          ON s.period = e.period AND s.vehicle_id = e.vehicle_id
         AND s.anchor_frame + 20 = e.frame_id
        WHERE s.label = 1
    """)).scalar()
    print(f"正样本能关联到真实事件的：{n_join} / 1610")

    n_orphan = conn.execute(text("""
        SELECT COUNT(*) FROM lane_change_event e
        LEFT JOIN trajectory t
          ON e.period = t.period AND e.vehicle_id = t.vehicle_id AND e.frame_id = t.frame_id
        WHERE t.frame_id IS NULL
    """)).scalar()
    print(f"孤儿事件（轨迹里找不到）：{n_orphan}（应为 0）")

    # 数据文件到底落在哪个盘？验证每张表的建表语句里带了 DATA DIRECTORY（普通权限即可）
    # 注：INFORMATION_SCHEMA.FILES 需要 PROCESS 权限，普通业务账号没有，故不查它
    print("各表建表语句中的 DATA DIRECTORY（应都指向 D:/MySQLData/...）：")
    for t in ["period", "trajectory", "lane_change_event", "sample", "experiment"]:
        ddl_text = conn.execute(text(f"SHOW CREATE TABLE {t}")).fetchone()[1]
        has_dd = "DATA DIRECTORY" in ddl_text.upper()
        print(f"   {t:20s} {'✓ 已指定 DATA DIRECTORY' if has_dd else '✗ 未指定！'}")

    print("各表占用空间（Data_length 近似）：")
    for row in conn.execute(text("SHOW TABLE STATUS")):
        m = row._mapping
        print(f"   {m['Name']:20s} {m['Data_length'] / 1024 / 1024:8.1f} MB")

    print("MySQL 已知的外部数据目录（应含 D:/MySQLData）：")
    for row in conn.execute(text("SELECT @@innodb_directories")):
        print("  ", row[0])

print(f"总用时 {time.time() - t0:.1f}s")
