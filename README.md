# 基于轨迹大数据的换道意图识别与预测

> 本科毕业设计 · 用高速公路真实车辆轨迹数据（NGSIM，10Hz），在车辆真正变道前 1~3 秒预测其换道意图与方向。

## 项目信息

| 项目 | 内容 |
|---|---|
| 作者 | jiangkejiaaa |
| 目标学院 | 重庆大学 智能汽车技术学院 |
| 计划周期 | 2026-12-23 — 2027-06-10 |
| 主数据集 | NGSIM（美国政府公开数据，10Hz，约 410 万行） |
| 加分数据集 | HighD（申请制，非商业免费，约 1 周审批） |
| 数据存储 | MySQL 8.0 关系数据库（轨迹 / 换道事件 / 样本 / 实验记录），数据文件位于 D 盘 `D:/MySQLData/lanechange` |
| 交互界面 | Streamlit 可视化与预测 Demo |

## 研究思路

```text
原始轨迹数据（NGSIM US-101，410 万行 txt）
    → 数据质检与清洗（CSV 截断问题、防抖动过滤、丢帧处理）
    → 换道事件识别（Lane_ID 跳变 + 复合键分组 + shift(-10) 防抖）
    → 滑动窗口特征工程（速度 / 加速度 / 横向速度 / 车头间距）
    → 样本与标签构造（过去 2 秒特征 → 未来 2 秒标签，防泄漏）
    → 存入 MySQL 数据库（trajectory / lane_change_event / sample / experiment）
    → 基线模型（逻辑回归 / 随机森林）
    → 对比实验与性能评价（模型 / 不平衡处理 / 预警时间 / 特征消融 / 跨时段泛化）
    → 可视化交互前端（数据看板 / 评估对比 / 换道意图预测 Demo）
    → 跨数据集泛化实验（NGSIM → HighD）
```

## 系统组成（三层架构）

| 层 | 内容 | 关键文件 |
|---|---|---|
| 数据层 | 轨迹、换道事件、样本入 MySQL（库 `lanechange`）；提供 SQL 查询与统计 | `code/05_build_db.py` |
| 模型层 | 基线模型训练、对比实验、性能评价、结果写回数据库 | `code/06_train_baseline.py`，`code/07_experiments.py` |
| 交互层 | Streamlit 网页：数据看板 / 事件分析 / 模型评估 / 预测 Demo | `app.py`（`streamlit run app.py`） |

## 数据库设计（MySQL 8.0）

数据库名 `lanechange`（utf8mb4），由 `code/05_build_db.py` 从原始数据一键重建（约 6.7 分钟）。
表数据文件存放在 D 盘 `D:/MySQLData/lanechange`（建表时用 `DATA DIRECTORY` 选项，并在 `my.ini` 中配置 `innodb_directories = D:/MySQLData`）。
连接凭据放在 `.env`（已加入 `.gitignore`，不进版本库；应用使用最小权限账号 `lane_user`）。

| 表 | 内容 | 规模 | 主键 / 关系 |
|---|---|---|---|
| `period` | 时段维表（3 个 15 分钟时段） | 3 行 | `period` 主键 |
| `trajectory` | 全量轨迹明细 | 4,098,933 行 | 复合主键 `(period, vehicle_id, frame_id)` |
| `lane_change_event` | 防抖动过滤后的真换道事件 | 1,670 行 | `event_id` 主键；外键 → `trajectory(period, vehicle_id, frame_id)` |
| `sample` | 换道意图样本（9 个特征 + 标签） | 11,270 行 | `sample_id` 主键；正样本经 `anchor_frame + 20 = 事件帧` 关联事件表 |
| `experiment` | 模型实验记录（模型、参数、指标） | 每次实验追加 | `exp_id` 主键 |

典型 SQL 查询（验收与论文图表数据）：

```sql
-- 各时段换道事件数（应与过滤后 722 / 473 / 475 一致）
SELECT period, COUNT(*) AS n FROM lane_change_event GROUP BY period ORDER BY period;

-- 方向分布（应与 left 1175 / right 495 一致）
SELECT direction, COUNT(*) AS n FROM lane_change_event GROUP BY direction;

-- 样本正负比例（应与 1610 / 9660 一致）
SELECT label, COUNT(*) AS n FROM sample GROUP BY label;

-- 左 / 右换道前 2 秒的平均速度对比
SELECT e.direction, AVG(s.v_vel_mean) AS avg_speed, COUNT(*) AS n
FROM sample s JOIN lane_change_event e
  ON s.period = e.period AND s.vehicle_id = e.vehicle_id
 AND s.anchor_frame + 20 = e.frame_id
WHERE s.label = 1 GROUP BY e.direction;
```

## 对比实验设计

| 编号 | 对比内容 | 设置 | 回答的问题 |
|---|---|---|---|
| A | 模型对比 | 逻辑回归 vs 随机森林 vs（可选）MLP / GBDT | 哪类模型适合换道意图预测 |
| B | 类别不平衡 | 原始 6:1 vs `class_weight` 加权 vs 过采样 vs 调整判定阈值 | 少数类召回与误报如何平衡 |
| C | 提前预警时间 | H = 5 / 10 / 15 / 20 帧（0.5 / 1 / 1.5 / 2 秒） | 预警越早，性能如何变化 |
| D | 特征消融 | 仅纵向 4 个 → + 横向运动 7 个 → 全特征 9 个 | 哪些特征真正在出力 |
| E | 跨时段泛化 | 时段 1+2 训练 → 时段 3 测试 | 时间外推能力，防泄漏检验 |

> 数据划分按 `(period, Vehicle_ID)` 分组：同一辆车的样本不同时出现在训练集与测试集，防止信息泄漏。
> 所有实验结果写入 `experiment` 表，指标对比表直接由 SQL 查询生成。

## 主要实验结果（截至 2026-12-26）

| 实验 | 关键结论 | 最佳结果（测试集 Macro-F1）|
|---|---|---|
| 基线（06）| 随机森林全面优于逻辑回归 | RF 0.7627 vs LR 0.6117（@0.5）|
| B 类别不平衡 | 阈值调整最划算（训练集内 OOF 选阈值）| RF @0.32 0.7721；LR @0.25 0.7141 |
| C 提前预警时间 | 提前量越短越好预测 | RF H=5（0.5s）0.9477 → H=20（2s）0.7721 |
| D 特征消融 | 横向运动特征是核心贡献 | speed4 0.5641 → +横向 0.7649 → all9 0.7721 |
| E 跨时段泛化 | 时间外推未掉点（RF 0.7792 vs 随机划分 0.7721）| RF @0.34 0.7792 |

> 全部 46 行实验结果已入库（`experiment` 表：baseline 2 / expB 12 / expC 16 / expD 12 / expE 4）。
> 一句话结论：随机森林 + 阈值调整（0.32~0.38）+ 横向运动特征是换道意图预测的最优组合；提前 2 秒 F1 0.77，提前 0.5 秒 F1 0.95，跨时段泛化不掉点。

## 可视化交互前端（Streamlit）

- **数据看板**：轨迹行数、换道事件数、样本数、正负比例等 KPI；时段 / 方向 / 车道分布图
- **换道事件分析**：按时段 / 方向 / 车道筛选，查看单车 20 帧换道过程轨迹
- **模型对比与评价**：指标对比表、ROC / PR 曲线、混淆矩阵、预警时间曲线
- **换道意图预测 Demo**：选择真实样本或输入特征，实时输出换道概率与方向

## 当前进度

- [x] 创建 GitHub 仓库与项目目录
- [x] 提交 HighD 申请（2026-12-24）
- [x] 下载并理解 NGSIM 数据
- [x] 识别换道事件，输出 lane_changes.csv
- [x] 构造换道样本数据集（11,270 条：正 1,610 / 负 9,660）
- [x] 数据库设计与建库（MySQL 8.0：轨迹 / 事件 / 样本 / 实验表，数据落 D 盘）
- [x] 训练基线模型（逻辑回归 / 随机森林）
- [x] 对比实验 B/C/D（类别不平衡处理 / 提前预警时间 / 特征消融）
- [x] 实验 E：跨时段泛化（时段 1+2 训练 → 时段 3 测试）
- [ ] 可视化交互前端（Streamlit：数据看板 / 评估对比 / 预测 Demo）
- [ ] 复试问答准备与英文自述
- [ ] 毕业论文撰写与答辩

## 目录结构

- `data/`：数据文件（`raw/` 原始数据、`processed/` 中间数据，均不上传；数据库文件在 D:/MySQLData/lanechange）
  - `lane_changes.csv`：候选换道事件（1,805）
  - `lane_changes_filtered.csv`：防抖动过滤后的真换道事件（1,670）
  - `lane_samples.csv`：换道意图样本集（11,270 × 14）
- `code/`：00 热身 → 01 数据检查 → 02 换道事件提取 → 03 防抖过滤 → 04 样本构造 → 05 建库 → 06 基线模型 → 07 实验B 不平衡 → 08 实验C 预警时间 → 09 实验D 特征消融 → 10 实验E 跨时段泛化
- `app.py`：可视化交互前端（Streamlit）
- `figs/`：分析图表（轨迹图、分布图、结果对比图）
- `notes/`：学习笔记、周复盘、术语表
- `paper/`：开题报告、论文与答辩材料

## 主要评估指标

- **Macro-F1**：主指标，类别不平衡下对少数类更公平（正样本仅占 14.3%，只用 Accuracy 会被多数类误导）
- **Recall / Precision**：分类别观察误报与漏报
- **ROC-AUC / PR-AUC**：阈值无关的排序质量，PR-AUC 对不平衡更敏感
- **混淆矩阵**：TP / FP / FN / TN
- **提前预警时间**：预警越早越有价值（0.5 / 1 / 1.5 / 2 秒）
- **训练 / 推理耗时**：评价系统可用性

## 说明

本仓库用于记录毕业设计的完整过程：代码、图表、笔记与论文材料。
原始数据因体积原因不纳入版本管理，详见 `.gitignore`；MySQL 数据库可通过建库脚本随时重建。
