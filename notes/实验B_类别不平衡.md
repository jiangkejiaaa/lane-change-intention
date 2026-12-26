# 实验 B：类别不平衡处理对比

## 一、任务

- 脚本：`code/07_exp_b_imbalance.py`
- 数据：MySQL `lanechange.sample` 表（11,270 条），与基线 06 完全相同的分组划分
  - 训练 8,996（正 1,249）| 测试 2,274（正 361）；按 `(period, vehicle_id)` 分组，交集 0
- 结果全部写入 MySQL `experiment` 表（`exp_group='expB'`）

## 二、对比方案（实验 B 三组）

- **A 默认阈值 0.5**：原始 vs `class_weight='balanced'`（LR / RF 各两版）
- **B 阈值调整**：训练集内按组 GroupKFold(5) 折外预测选最优阈值，再拿到测试集上评
- **C 过采样**：只对训练集正样本有放回重采样到 1:1 / 1:3（阈值 0.5）

## 三、结果（测试集 2,274 条，正 361）

| 方案 | 阈值 | Precision | Recall | Macro-F1 | ROC-AUC | PR-AUC | Acc |
|---|---|---|---|---|---|---|---|
| LR（原始） | 0.5 | 0.7791 | 0.1856 | 0.6117 | 0.7456 | 0.5004 | 0.8624 |
| LR + class_weight | 0.5 | 0.3057 | 0.6731 | 0.6114 | 0.7501 | 0.4808 | 0.7054 |
| RF（原始） | 0.5 | 0.7887 | 0.4654 | 0.7627 | 0.8718 | 0.6780 | 0.8953 |
| RF + class_weight | 0.5 | 0.7895 | 0.4155 | 0.7408 | 0.8760 | 0.6662 | 0.8896 |
| **LR + 阈值** | **0.25** | 0.5897 | 0.4460 | **0.7141** | 0.7456 | 0.5004 | 0.8628 |
| LR + class_weight + 阈值 | 0.67 | 0.5742 | 0.4072 | 0.6972 | 0.7501 | 0.4808 | 0.8580 |
| **RF + 阈值** | **0.32** | 0.6369 | **0.5928** | **0.7721** | 0.8718 | 0.6780 | 0.8817 |
| RF + class_weight + 阈值 | 0.28 | 0.6141 | 0.6039 | 0.7679 | 0.8760 | 0.6662 | 0.8769 |
| LR 过采样 1:1 | 0.5 | 0.3047 | 0.6676 | 0.6106 | 0.7492 | 0.4849 | 0.7054 |
| RF 过采样 1:1 | 0.5 | 0.6806 | 0.4958 | 0.7530 | 0.8731 | 0.6632 | 0.8830 |
| LR 过采样 1:3 | 0.5 | 0.6667 | 0.3380 | 0.6868 | 0.7462 | 0.4948 | 0.8681 |
| RF 过采样 1:3 | 0.5 | 0.7431 | 0.4488 | 0.7477 | 0.8656 | 0.6577 | 0.8879 |

## 四、结论

1. **只加 `class_weight='balanced'` 不是万能药**：LR 的 Recall 从 0.19 飙到 0.67，但 Precision 从 0.78 掉到 0.31，Macro-F1 几乎没变（.6117→.6114）——它只是把决策边界往少数类挪，阈值不改等于白搭。
2. **阈值调整最划算**：LR .6117→**0.7141**（阈值 0.25），RF .7627→**0.7721**（阈值 0.32）；RF 在 0.32 时 Recall .4654→.5928（多抓回 46 个换道），Precision 仍有 .6369。
3. **过采样是"用重复换召回"**：LR 1:3 过采样 F1 .6868（有用但不是最优）；RF 过采样反而略降（.7627→.7530/.7477）——随机森林对重复样本不敏感，多余的复制几乎白费。
4. **当前最优**：RF + 阈值 0.32 → Macro-F1 **0.7721** / Recall 0.5928 / Precision 0.6369；RF + class_weight + 阈值 0.28 → F1 .7679 / Recall .6039。
5. **方法论要点（论文可写）**：阈值必须在"模型没见过的数据"上选。最初用训练集内部验证集选阈值，RF 的 Macro-F1 直接 1.0（树模型记住了训练样本 → 虚高）；改用 **训练集内 GroupKFold(5) 折外预测（OOF）** 后才有可信数字，测试集全程不参与。

## 五、experiment 表：实验多了怎么分得清

问题：实验变多（A~E 五组、几十行）后，全靠 `notes` 前缀区分（`06_baseline` / `07_expB`）太脆弱——查询难写、容易看错、也不便做论文图表。

**解决方案：结构化字段 + 索引**（已落地）

`experiment` 表新增 3 列：

| 列 | 含义 | 取值示例 |
|---|---|---|
| `exp_group` | 实验组（哪一组对比实验） | `baseline` / `expB` / `expC` / `expD` / `expE` |
| `exp_variant` | 组内变体名（哪个配置） | `RF_thr0.32`、`LR_balanced`、`LR_oversample_1to1` |
| `threshold_val` | 判定阈值（数值型，可排序筛选） | 0.5 / 0.32 / 0.25 |

并建了 `idx_exp_group`、`idx_exp_variant` 索引；`exp_time` 保留，可查"哪次实验是什么时候跑的"。

回填结果：14 行历史数据已自动归类——`baseline` 2 行 + `expB` 12 行。

**以后查数据就用结构化字段，不再解析 notes**：

```sql
-- 只看实验 B，按 Macro-F1 排名
SELECT model_name, threshold_val, macro_f1, recall_score, precision_score
FROM experiment WHERE exp_group='expB' ORDER BY macro_f1 DESC;

-- 五组实验各取最好成绩（实验全做完后的论文对比表）
SELECT exp_group, model_name, MAX(macro_f1) AS best_f1
FROM experiment GROUP BY exp_group, model_name;

-- 实验 C 某提前量的全部模型
SELECT * FROM experiment WHERE exp_group='expC' AND exp_variant LIKE '%H10%';
```

**写入约定**（已改好 05/06/07 三个脚本）：

- 每个实验脚本写入时必带 `exp_group`、`exp_variant`、`threshold_val` 三列；
- 重跑清理改为 `DELETE FROM experiment WHERE exp_group='expB'`（不再用 notes LIKE，避免把别的实验误删）；
- `05_build_db.py` 的建表 DDL 同步更新，重建库时 schema 不缺列。
- ⚠️ 注意：05 重跑会删表重建、清空 experiment 结果，有实验数据后别随便重跑 05；要备份可 `mysqldump lanechange experiment > experiment_backup.sql`。

## 六、踩坑记录

- **原型第一版：验证集选阈值虚高** → RF 的 Macro-F1 到 1.0，因为验证集来自训练集内部（树模型已经记住）→ 改用 GroupKFold 折外预测选阈值；**测试集全程不动**。
- **PowerShell 引号**：内联 Python 字符串含双引号被 PowerShell 解析坏 → 写成 `.py` 文件再跑，不要用 `-c` 内联复杂字符串。
