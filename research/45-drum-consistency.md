# 45 · 训练时配对分数一致惩罚：真阳性保留与误报控制

[返回首页](../README.md) · [06 Groove 历史评估](06-groove.md) · [41 配对鼓保留](41-drum-retention.md) · [43 RMS 与旋律对照](43-drum-level-control.md) · [复算脚本](drum_consistency.py) · [专项测试](test_drum_consistency.py) · [主快照](data/drum_consistency.csv) · 本地模型、明细、日志与复算（本地材料）

本页检验：在 06 `mixed` 的训练目标上，只给**四鼓列**增加固定惩罚 `||Delta W_drums||²`（`Delta` 为配对训练段 X−D 特征差），能否在保持真阳性的同时控制误报。**不调参、不校时、不改默认、不搜索系数；仅使用原立体声输入；测试标签不参与训练或阈值校准。** 这是以 06 `mixed` 为基线、41 同六段为探索复测的诊断；六段与采样库均已见过，**不是独立泛化验证**。

## 1. 训练设计、复原与隔离

- **核验与来源**：`TEMP/auto-first-time-eval/source.zip`（`1c7fe9af...2b4c8349`）、Groove 12 文件与 `info.csv`（`3e17eef2...4e6b11b`）、06 快照 `groove_eval.csv`（`9cb5fee9...462c91f`）、41 快照 `drum_retention.csv`（`501ad309...2853538aa`）及 41 明细哈希均按 41 流程核验。原模型 `local/voices.npz`（`4ea3b7da...a847ace`）与 `local/voices-joint-mixed.npz`（`22eccf1a...adb25e7`）读取前后哈希不变。推理前冻结的三个新模型文件保存在 `local/drum-consistency-45/build/models/`（本地材料），推理后重算哈希未变（`raw/models.csv`（本地材料））。
- **训练组成完全复用 06**：合成种子 11–14（4×4,000 行）＋ 6 段 train 原鼓 D（15,798 行）＋ 6 段随机叠加 X（`train_pair(..., seed=101+records_index)`，records 序号 0–5 → 种子 101–106，15,798 行），共 **47,596** 行；`center`、`bias` 为全训练均值，岭系数固定 10，阈值直接复制原模型 `[0.23, 0.15, 0.24, 0.19, 0.18, 0.22, 0.17]`。`groove_eval.fit_joint(mixed=True)` 重训结果与本地 `voices-joint-mixed.npz` **全部数组精确相等**（`names/center/bias/weights/thresholds`，`raw/model_arrays.csv`（本地材料））。
- **配对特征与标签**：六段 train D/X 特征行数分别为 3,790 / 2,348 / 3,615 / 2,025 / 2,233 / 1,787，六段均 `tail_diff=0`；四鼓标签在公共前缀 **6/6 完全对齐**；三旋律标签 0/6 相等（X 叠加了随机旋律，符合预期）。脚本仍按公共前缀实现并记录 1 帧尾差策略（`tail_diff_policy=penalty_uses_common_prefix_only;fit_uses_all_rows`），单元测试覆盖 1 帧尾差；**原拟合数据未截断**（`raw/training_pairs.csv`（本地材料）、`raw/paired_delta.csv`（本地材料））。
- **三个冻结模型**（系数固定，无搜索；惩罚只作用于 kick/snare/oh/ch 四列，三旋律列权重直接保持 mixed06 原值）：

| ID | 训练规则 | Δ 行数 / ΣΔ² | 权重相对 mixed06 的 L2 差 | 训练目标 |
|---|---|---:|---:|---|
| `mixed06` | λ=0 复原 06 mixed | 0 / 0 | 0.000000 | SSE 4384.356702 + 岭 1.605161 = 4385.961863 |
| `aligned` | λ=1，Δ=X−D 直接差（不另中心化） | 15,798 / 30,240,809.42 | 0.070892 | SSE 4422.711215 + 岭 1.315811 + 惩罚 113.149930 = 4537.176956 |
| `mismatch` | λ=1，Δ=X−roll(D,+100)，各段公共前缀内环移 | 15,798 / 34,381,297.62 | 0.100295 | SSE 4504.331264 + 岭 1.179944 + 惩罚 169.045881 = 4674.557089 |

- **等价与隔离核验**：三种 Δ 模式在 λ=0 时都**逐位精确复原** mixed06 权重；正常方程最大残差 1.04e-11 / 1.56e-11 / 1.41e-11；`aligned` 权重使 aligned 惩罚由 208.2065 降至 113.1499，`mismatch` 权重使 mismatch 惩罚由 507.5417 降至 169.0459。增广最小二乘 `min ||[Xc;Δ]W−[Yc;0]||²+10||W||²` 在合成数据与实际训练法方程均验证等价（专项测试与 `raw/training.csv`（本地材料））。训练只读取 Groove train 6 段与合成种子；train/test 无交集，`collect_inputs` 在模型冻结保存并重载后才读取测试音频。错配滚动在每段内独立执行，不跨段（`mismatch_within_segment=1`，6/6）。
- **基线逐点复原**：`mixed06` 在 41 的 D/D+T/T 六段预测逐行、匹配索引逐对一致，544 个参考 × 14 字段 × 3 输入的 22,848 个字段全部一致；41 快照 `mixed06` 35/35 个 all 层指标行一致（`raw/endpoint_restore41.csv`（本地材料）、`raw/baseline41_snapshot.csv`（本地材料））。原 D 命中 337、混音命中 231 与 41 一致。

## 2. 主结果（六段 D / D+T / T，±25 ms，544 个鼓参考）

### 2.1 四鼓微平均（TOTAL，drums4）

`自保留率 = both / 当前模型 D TP`；`T误报/巧合/重叠` 中 T 无鼓参考，全部鼓类输出计误报，不扣 D+T 的 TP/FP。

| 模型 | D TP/FP/FN | D F1 | D+T TP/FP/FN | D+T P/R/F1 | 双/丢/增/未 | 自保留率 | T误报/巧合/重叠 |
|---|---|---|---:|---|---:|---:|---|
| `mixed06` | 337/45/207 | 0.727862 | 231/40/313 | 0.852399/0.424632/0.566871 | 231/106/0/207 | 0.685460 | 90/9/5 |
| `aligned` | 297/20/247 | 0.689895 | 205/5/339 | 0.976190/0.376838/0.543767 | 204/93/1/246 | 0.686869 | 14/2/0 |
| `mismatch` | 223/1/321 | 0.580729 | 108/0/436 | 1.000000/0.198529/0.331288 | 107/116/1/320 | 0.479821 | 0/0/0 |

- **误报被压低，但真阳性损失更大**：`aligned` 的 D+T FP 40→5、T 鼓误报 90→14，但 TP 231→205、FN 313→339，四鼓 F1 **0.5669→0.5438**（−0.0231）；D 也掉到 297 TP、F1 0.7279→0.6899。`mismatch` 几乎不再误报（D+T FP 0、T 误报 0），但 D+T TP 仅 108、F1 0.3313，D TP 223。两种惩罚下**救回相对 mixed06 均为 0**；`added=1` 的索引本来就被 mixed06 混音命中（只是相对本模型 D 为 added），不是救回。

### 2.2 每族合计（TOTAL，all；格式 D TP/FP/FN；D+T TP/FP/FN / F1；四格 双/丢/增/未；自保留率；T 误报）

| 模型 | 族 | D TP/FP/FN | D+T TP/FP/FN | D+T F1 | 双/丢/增/未 | 自保留率 | T 误报 |
|---|---|---|---:|---|---:|---:|
| `mixed06` | kick | 138/25/3 | 111/15/30 | 0.831461 | 111/27/0/3 | 0.804348 | 12 |
| `mixed06` | snare | 119/6/58 | 94/3/83 | 0.686131 | 94/25/0/58 | 0.789916 | 0 |
| `mixed06` | oh | 0/12/13 | 0/0/13 | 0.000000 | 0/0/0/13 | — | 0 |
| `mixed06` | ch | 80/2/133 | 26/22/187 | 0.199234 | 26/54/0/133 | 0.325000 | 78 |
| `mixed06` | drums4 | 337/45/207 | 231/40/313 | 0.566871 | 231/106/0/207 | 0.685460 | 90 |
| `aligned` | kick | 136/17/5 | 102/3/39 | 0.829268 | 102/34/0/5 | 0.750000 | 7 |
| `aligned` | snare | 110/2/67 | 90/2/87 | 0.669145 | 90/20/0/67 | 0.818182 | 0 |
| `aligned` | oh | 0/0/13 | 0/0/13 | 0.000000 | 0/0/0/13 | — | 0 |
| `aligned` | ch | 51/1/162 | 13/0/200 | 0.115044 | 12/39/1/161 | 0.235294 | 7 |
| `aligned` | drums4 | 297/20/247 | 205/5/339 | 0.543767 | 204/93/1/246 | 0.686869 | 14 |
| `mismatch` | kick | 96/0/45 | 40/0/101 | 0.441989 | 40/56/0/45 | 0.416667 | 0 |
| `mismatch` | snare | 95/1/82 | 65/0/112 | 0.537190 | 65/30/0/82 | 0.684211 | 0 |
| `mismatch` | oh | 0/0/13 | 0/0/13 | 0.000000 | 0/0/0/13 | — | 0 |
| `mismatch` | ch | 32/0/181 | 3/0/210 | 0.027778 | 2/30/1/180 | 0.062500 | 0 |
| `mismatch` | drums4 | 223/1/321 | 108/0/436 | 0.331288 | 107/116/1/320 | 0.479821 | 0 |

- 三个模型的开镲 `oh` 均 0 命中、D+T F1=0，自保留率保持空白（空分母）；`aligned` 与 `mismatch` 的四个鼓族 D+T F1 均低于 `mixed06`。闭镲 `ch` 是主要受损族（`aligned` TP 26→13、`mismatch` 26→3；后者 `ch` 仅剩 1 个 added）。

### 2.3 逐段四鼓微平均（TOTAL 口径同 2.1；共同分母为该段 mixed06 原 D 命中数）

| 段 | 模型 | D TP/FP/FN | D+T TP/FP/FN | D+T F1 | 自保留率 | 共同命中/分母（共同丢失） | 全544 救回/丢失 | T 误报 |
|---|---|---|---:|---:|---:|---|---:|---:|
| `drummer1/eval_session/1` | `mixed06` | 64/1/74 | 49/2/89 | 0.518519 | 0.765625 | 49/64（0） | 0/0 | 11 |
|  | `aligned` | 57/1/81 | 49/0/89 | 0.524064 | 0.859649 | 49/64（0） | 0/0 | 0 |
|  | `mismatch` | 49/0/89 | 31/0/107 | 0.366864 | 0.632653 | 31/64（18） | 0/18 | 0 |
| `drummer3/session1/11` | `mixed06` | 37/7/0 | 32/13/5 | 0.780488 | 0.864865 | 32/37（0） | 0/0 | 11 |
|  | `aligned` | 37/1/0 | 29/1/8 | 0.865672 | 0.783784 | 29/37（3） | 0/3 | 0 |
|  | `mismatch` | 28/0/9 | 6/0/31 | 0.279070 | 0.214286 | 6/37（26） | 0/26 | 0 |
| `drummer5/eval_session/7` | `mixed06` | 62/16/67 | 39/9/90 | 0.440678 | 0.629032 | 39/62（0） | 0/0 | 24 |
|  | `aligned` | 58/15/71 | 27/1/102 | 0.343949 | 0.448276 | 27/62（12） | 0/12 | 7 |
|  | `mismatch` | 40/0/89 | 17/0/112 | 0.232877 | 0.425000 | 17/62（22） | 0/22 | 0 |
| `drummer7/eval_session/1` | `mixed06` | 50/9/14 | 28/8/36 | 0.560000 | 0.560000 | 28/50（0） | 0/0 | 22 |
|  | `aligned` | 44/2/20 | 21/3/43 | 0.477273 | 0.477273 | 21/50（7） | 0/7 | 7 |
|  | `mismatch` | 18/0/46 | 9/0/55 | 0.246575 | 0.500000 | 9/50（19） | 0/19 | 0 |
| `drummer8/eval_session/7` | `mixed06` | 78/12/21 | 44/1/55 | 0.611111 | 0.564103 | 44/78（0） | 0/0 | 11 |
|  | `aligned` | 60/1/39 | 41/0/58 | 0.585714 | 0.683333 | 41/78（3） | 0/3 | 0 |
|  | `mismatch` | 50/1/49 | 35/0/64 | 0.522388 | 0.680000 | 35/78（9） | 0/9 | 0 |
| `drummer9/session1/7` | `mixed06` | 46/0/31 | 39/7/38 | 0.634146 | 0.847826 | 39/46（0） | 0/0 | 11 |
|  | `aligned` | 41/0/36 | 38/0/39 | 0.660870 | 0.926829 | 38/46（1） | 0/1 | 0 |
|  | `mismatch` | 38/0/39 | 10/0/67 | 0.229885 | 0.263158 | 10/46（29） | 0/29 | 0 |

- `aligned` 仅在三段小幅提高 F1（`drummer1`、`drummer3`、`drummer9`），在 `drummer5/7/8` 下降；`mismatch` 六段全部下降。TP 损失遍布所有段，不是单一段异常。

### 2.4 固定 mixed06 原 D 的 337 个命中为共同分母（防止降低 D 分母夸大保留）

| 模型 | 共同分母 | 共同混音命中/337 | 共同保留率 | 相对 mixed06 混音救回 | 丢失 | 各自 D TP | 各自自保留率 | 全 544 点混音救回/丢失 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `mixed06` | 337 | 231 | 0.685460 | 0 | 0 | 337 | 0.685460 | 0/0 |
| `aligned` | 337 | 205 | 0.608309 | 0 | 26 | 297 | 0.686869 | 0/26 |
| `mismatch` | 337 | 108 | 0.320475 | 0 | 123 | 223 | 0.479821 | 0/123 |

- `aligned` 的**自保留率 0.686869 甚至略高于 mixed06 的 0.685460**，但这是因为 D TP 分母从 337 降到 297（both 231→204）；固定 337 分母后只有 **205/337 = 0.608309**，并丢失 mixed06 原有 231 个混音命中中的 **26** 个。`mismatch` 固定分母保留率仅 **108/337 = 0.320475**、丢失 123 个。二者相对 mixed06 混音**救回均为 0**；全部 544 个参考点的混音得失与共同分母一致（救回 0，丢失 26/123），逐索引明细见 `raw/mix_index_changes.csv`（本地材料） 与 `raw/reference_events.csv`（本地材料）。`aligned` 的 1 个 added 索引（`drummer5/eval_session/7` ch `ref_index=62`）已被 mixed06 的 D 与混音同时命中，因此不属于救回。

### 2.5 FirstTime 7KA 原立体声七族回归（按 06 口径，±25 ms；±50 ms 数值相同）

`mixed06` 的 14 行（7 族×2 容差）与 06 快照 `FirstTime7KA/mixed` **14/14 精确一致**；三旋律族在三个模型间逐行相同（三旋律列未改）。完整见 `raw/first_time_7ka.csv`（本地材料）。

| 族 | 参考 | `mixed06` 命中/预测/F1 | `aligned` 命中/预测/F1 | `mismatch` 命中/预测/F1 |
|---|---:|---|---|---|
| bass | 87 | 65/86/0.751445 | 65/86/0.751445 | 65/86/0.751445 |
| piano | 237 | 190/235/0.805085 | 190/235/0.805085 | 190/235/0.805085 |
| lead | 384 | 379/387/0.983139 | 379/387/0.983139 | 379/387/0.983139 |
| kick | 143 | 109/114/0.848249 | 62/63/0.601942 | 52/52/0.533333 |
| snare | 65 | 62/140/0.604878 | 58/90/0.748387 | 52/63/0.812500 |
| oh | 159 | 117/117/0.847826 | 85/85/0.696721 | 80/80/0.669456 |
| ch | 508 | 110/143/0.337942 | 53/57/0.187611 | 38/39/0.138940 |

- 7KA 上 `aligned`/`mismatch` 只通过大幅减少预测数压低误报：snare F1 因 FP 140→90→63 而上升，但 kick/oh/ch 命中大幅下降（ch 110→53→38），并非整体识别提升；三旋律族完全未变。

### 2.6 未阈值化分数差均方（D+T 与 D 的逐帧分数差；避免把分数收缩误当识别提升）

全帧：每段每族 1,372 帧，六段合计 8,232 观测；`drums4` 合并四族共 32,928。鼓参考最近帧：对每个鼓参考取时间最近帧（`floor(ms/10+0.5)` 截断到公共特征范围）后，取该族两输入原始分数的平方差均值；参考数 kick 141、snare 177、oh 13、ch 213，合计 544。完整见 `raw/score_difference.csv`（本地材料）。

| 模型 | 族 | 全帧 MSE | 最近帧 MSE | `std(D)` | `std(D+T)` | `std` 比 |
|---|---|---:|---:|---:|---:|---:|
| `mixed06` | kick | 0.0027087 | 0.0187112 | 0.078609 | 0.064619 | 0.822 |
|  | snare | 0.0051435 | 0.0243084 | 0.084517 | 0.070851 | 0.838 |
|  | oh | 0.0016757 | 0.0012767 | 0.033432 | 0.037828 | 1.132 |
|  | ch | 0.0021542 | 0.0075499 | 0.041902 | 0.043472 | 1.037 |
|  | drums4 | 0.0029205 | 0.0157456 | 0.063809 | 0.056015 | 0.878 |
| `aligned` | kick | 0.0016805 | 0.0100911 | 0.064086 | 0.054996 | 0.858 |
|  | snare | 0.0030263 | 0.0110152 | 0.064967 | 0.059593 | 0.917 |
|  | oh | 0.0010576 | 0.0007672 | 0.026941 | 0.030551 | 1.134 |
|  | ch | 0.0011871 | 0.0036036 | 0.031556 | 0.034050 | 1.079 |
|  | drums4 | 0.0017379 | 0.0076288 | 0.050368 | 0.046677 | 0.927 |
| `mismatch` | kick | 0.0011337 | 0.0060866 | 0.045221 | 0.038424 | 0.850 |
|  | snare | 0.0020912 | 0.0072916 | 0.049433 | 0.044550 | 0.901 |
|  | oh | 0.0009657 | 0.0006724 | 0.024757 | 0.028385 | 1.147 |
|  | ch | 0.0009747 | 0.0028616 | 0.026587 | 0.029971 | 1.127 |
|  | drums4 | 0.0012913 | 0.0050866 | 0.038362 | 0.036138 | 0.942 |

- `aligned` 四鼓全帧 MSE 降 40.5%、最近帧 MSE 降 51.6%；`mismatch` 分别降 55.8%/67.7%；同时两模型分数标准差也明显收缩（`drums4` D `std` 0.0638→0.0504→0.0384，D+T `std` 0.0560→0.0467→0.0361）。分数差 MSE 变小反映的是权重与分数收缩，**不能据此声称识别提升**；它与 TP 下降同时发生。

## 3. 失败例（确定性规则，完整见 `raw/failures.csv`（本地材料））

| 规则 | 模型/段/族 | 参考时间 ms（最近旋律 ms） | 基线 D/D+T | 当前 D/D+T | 说明 |
|---|---|---|---:|---:|---|
| `common_lost_worst_segment_family` | `aligned` `drummer5/eval_session/7` ch `ref=0` | 0.0（0.0） | 1/1 | 1/0 | 该段族丢失 10 个基线 D 命中且混音命中的参考 |
| `baseline_d_hit_lost_in_current_d` | `aligned` `drummer8/eval_session/7` ch `ref=1` | 204.710329（97.567472） | 1/0 | 0/0 | 相对 mixed06 D 分母丢失 18 个参考 |
| `own_lost_worst_segment_family` | `aligned` `drummer7/eval_session/1` kick `ref=2` | 1078.805319（7.376748） | 1/1 | 1/0 | 自身 D 命中在加入旋律后丢失 22 个 |
| `common_lost_worst_segment_family` | `mismatch` `drummer9/session1/7` kick `ref=1` | 332.5（11.071429） | 1/1 | 1/0 | 该段族丢失 19 个基线 D+混音命中 |
| `baseline_d_hit_lost_in_current_d` | `mismatch` `drummer8/eval_session/7` ch `ref=1` | 204.710329（97.567472） | 1/0 | 0/0 | 相对 mixed06 D 分母丢失 28 个参考 |
| `own_lost_worst_segment_family` | `mismatch` `drummer9/session1/7` kick `ref=1` | 332.5（11.071429） | 1/1 | 1/0 | 自身 D 命中在加旋律后丢失 18 个 |
| `mismatch_lost_vs_aligned_worst_segment_family` | `mismatch` `drummer9/session1/7` kick `ref=1` | 332.5（11.071429） | 1/1 | 1/0 | 错配相对对齐同段族丢失 19 个 aligned 混音命中 |

- 失败例显示惩罚不仅压掉误报，也压掉真实鼓点：`aligned` 连基线 D 命中都能因分数收缩而丢失；`mismatch` 的错配差分把它进一步放大为全段族大量漏检。**错配惩罚也可能抑制真实节奏**，不能把对齐惩罚解释成只针对“旋律干扰”的定向修复。

## 4. 复算、测试、日志与产物

项目根目录 PowerShell（先确认 `$d = Join-Path $env:TEMP 'auto-first-time-eval'` 下 `source.zip`、`groove`、`libs` 存在）：

```powershell
$d = Join-Path $env:TEMP 'auto-first-time-eval'
$env:PYTHONPATH = "$d\libs;research"
py -B research/drum_consistency.py --root "$d\groove" --archive "$d\source.zip" --out local/drum-consistency-45/build --snapshot research/data/drum_consistency.csv
py -B research/drum_consistency.py --root "$d\groove" --archive "$d\source.zip" --out local/drum-consistency-45/recompute-1
py -B research/drum_consistency.py --root "$d\groove" --archive "$d\source.zip" --out local/drum-consistency-45/recompute-2
py -B research/drum_consistency.py --compare local/drum-consistency-45/build local/drum-consistency-45/recompute-1 local/drum-consistency-45/recompute-2
py -B -m unittest discover -s research -p test_drum_consistency.py -v
py -B -m unittest discover -s research
py -B research/reproduce.py
```

- **主快照**：[`research/data/drum_consistency.csv`](data/drum_consistency.csv)，105 数据行，21,602 字节，SHA-256 `48603cdf37ff2d1b6288ece4e87a008624aea6e647dc77d23b37c364455c136f`；与 `local/drum-consistency-45/build/`、`recompute-1/`、`recompute-2/` 三份输出逐字节一致。
- **模型与本地明细**：三个冻结模型 `local/drum-consistency-45/build/models/{mixed06,aligned,mismatch}.npz`（各 44,506 字节，SHA-256 分别为 `22eccf1a...adb25e7`、`112378cc...df246c7`、`8bc5af5e...4ad39e`）；`build/raw/` 共 16 个 CSV，`recompute-1/raw/`、`recompute-2/raw/` 全部逐字节一致。行数：`training_pairs.csv` 16、`paired_delta.csv` 6、`training.csv` 3、`model_arrays.csv` 21、`models.csv` 3、`inputs.csv` 6、`gates.csv` 54、`predictions.csv` 1,616、`matched_events.csv` 1,412、`reference_events.csv` 1,632、`mix_index_changes.csv` 1,632、`endpoint_restore41.csv` 18、`baseline41_snapshot.csv` 35、`first_time_7ka.csv` 42、`score_difference.csv` 105、`failures.csv` 7。
- **实际退出码与日志**（均 0）：构建 build.log（本地材料）（50.643 s）；两次新路径重训 recompute-1.log（本地材料）（57.157 s）、recompute-2.log（本地材料）（67.5 s）；模型数组与 CSV/字节比对 recompute-compare.log（本地材料） `RESULT=IDENTICAL`；专项 12 项通过 4.997 s targeted-tests.log（本地材料）；全量 **375 项通过** 350.433 s full-unittest.log（本地材料）；`reproduce.py` 输出 `OK - community, sections, pairs, corpus`（0.368 s）reproduce.log（本地材料）。
- **专项覆盖**：训练隔离（仅合成种子 11–14、train 段与 101–106 叠加种子，test 行不进入训练）；零惩罚逐位复原 mixed06；增广最小二乘/法方程等价；错配环移不跨段及 1 帧尾差公共前缀；三旋律列逐位不变；FirstTime 7KA 基线 14/14 与 41 逐点复原；共同分母 337、全 544 点得失与逐索引闭合、防分母夸大；未阈值化 MSE 与失败例闭合；旧研究与本地基线哈希不变；已有路径/旧目录/CLI 防覆盖；两次独立重训模型数组与全部 CSV 逐字节一致。
- **README 追加**：原 9,026 字节（SHA-256 `9eea26b9...525c99`）末尾追加 100 字节 45 链接后为 9,126 字节（SHA-256 `5c1f0987...b663cc`），`prefix_preserved 1`（readme-append.log（本地材料））。

## 5. 局限与风险

- **同一采样库、已见片段，不是独立验证**：Groove 六测试段与 7KA 旋律层均已在 06/39/41/43 使用；`mixed06` 基线还使用了六段真实 Groove train 演奏与《First Time》同库采样随机旋律；没有新曲、鼓手、音色或真人标注，也没有显著性检验或置信区间。19 号以后的其他曲目未用于本页结论。
- **不能宣称独立泛化或“保留真阳性”**：固定 337 共同分母下 `aligned` 混音命中 231→205、损失 26 且救回 0，D+T F1 0.5669→0.5438；`mismatch` 命中 231→108、损失 123，F1 0.3313。两者主要效果是分数收缩、预测数与误报下降，真阳性同时下降；`aligned` 的自保留率略升来自 D 分母缩小，已用共同分母纠正。
- **错配惩罚也会抑制真实节奏**：`aligned` 与 `mismatch` 只改变 Δ 的配对方式，错配（环移 +100 帧）并非“只惩罚错误旋律干扰”的安全对照；其大幅漏检（包括近旋律与远旋律参考）说明一致性约束可能惩罚真实鼓节奏。未阈值化 MSE 降低只是分数收缩，不能当作识别提升。
- **统计与工程边界**：仅原立体声、±25 ms、544 个参考（oh 仅 13 个且全模型 0 命中，保留率空分母），未做听辨、±50 ms 非主口径、下混、调参、校时或阈值搜索；三个训练配对在真实数据上尾差为 0，1 帧尾差分支由合成单元测试覆盖。原始曲包、Groove、模型与明细仅本地使用；仅新增 `research/drum_consistency.py`、`test_drum_consistency.py`、`45-drum-consistency.md`、`data/drum_consistency.csv` 与 `local/drum-consistency-45/`，并在 README 末尾保留原字节追加 45 链接；未修改旧脚本/模型/快照/默认，未联网、未提交。
