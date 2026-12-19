# 49 · 训练鼓手留出阈值校准：配对惩罚与共同分母复测

[返回首页](../README.md) · [45 配对一致性惩罚](45-drum-consistency.md) · [41 配对鼓保留](41-drum-retention.md) · [43 RMS 对照](43-drum-level-control.md) · [06 Groove](06-groove.md) · [复算脚本](drum_calibration.py) · [专项测试](test_drum_calibration.py) · [主快照](data/drum_calibration.csv) · 本地模型、明细、日志与复算（本地材料）

48 号表明 45 号的固定原阈值受到分数收缩影响。本页用**同一训练鼓手留出流程**公平校准 `mixed06`、`aligned`、`mismatch` 的三个模型四鼓阈值，再在已见六段测试与 FirstTime7KA 上分开报告**阈值校准**与**配对一致性训练**的贡献。**不转派、不改默认、不覆盖旧文件、不提交、不联网、不校时；仅使用原立体声输入；测试输入、测试标签及输出不参与校准或选模型。** 校准折来自已使用的六段真实训练演奏，六段测试与 7KA 也已在 06/39/41/43/45 使用；**校准折分数不是独立验证，本页全部是探索性复测**。

## 1. 设计、留出隔离与冻结

- **来源核验**：`TEMP/auto-first-time-eval/source.zip`（`1c7fe9af...2b4c8349`）、Groove 12 文件与 `info.csv`（`3e17eef2...4e6b11b`）在运行中由 `groove_data.verify` 核验；06 快照 `groove_eval.csv`（`9cb5fee9...462c91f`）、41 快照 `drum_retention.csv`（`501ad309...2853538aa`）与 41 原始明细由 `drum_level_control.load_study41_evidence` 核验；45 快照 `drum_consistency.csv`（`48603cdf...55c136f`）、45 原始 `training_pairs/predictions/matched_events/reference_events/mix_index_changes/gates/inputs/first_time_7ka` 与三模型 `mixed06/aligned/mismatch` 的 SHA-256 固定核验，**45 的 build、recompute-1、recompute-2 三个模型副本逐字节等于预期哈希**。45 的 `model_arrays.csv` 与本地模型只读；运行前后重算哈希不变。
- **训练数据完全复用 45 `build_training_pairs`**：合成种子 11–14（4×4,000 行）＋ Groove train 六段 D（15,798 行）＋ 六段随机旋律叠加 X（`train_pair(..., seed=101+records_index)`，records 索引 0–5 → 种子 101–106，15,798 行），共 **47,596** 行。本页 `raw/training_pairs.csv` 与 45 原始表**逐字节相同**（SHA-256 `13f53551...ef33bc94`）；未改索引、种子或任何样本行。
- **三折训练鼓手留出**：`drummer4`、`drummer6`、`drummer10` 各两段，每次扣除该鼓手两段的 **D、X 和 delta 行**，只用剩余两鼓手四段的 D/X 与全部合成 11–14 重新求 `center`、`bias`、岭系数 10 的法方程；`mixed06` 无惩罚，`aligned`/`mismatch` 只用剩余四段的 `build_delta` 构造一致性 Gram 矩阵（系数固定 1；`mismatch` 在每段公共前缀内 `roll(+100)`，不跨段）。保留原始 records 索引与 `101+i` 种子。`raw/fold_data.csv` 逐折记录扣除闭合：

| 折 | 留出鼓手 | 留出段 | 训练行 | 留出行（D+X） | 剩余 delta 行 | Gram 扣除最大差（aligned） |
|---:|---|---|---:|---:|---:|---:|
| 0 | drummer4 | drummer4/session1/3;drummer4/session1/4 | 35,320 | 12,276 | 9,660 | 9.46e-11 |
| 1 | drummer6 | drummer6/session1/1;drummer6/session1/3 | 36,316 | 11,280 | 10,158 | 8.00e-11 |
| 2 | drummer10 | drummer10/session1/6;drummer10/session1/7 | 39,556 | 8,040 | 11,778 | 5.09e-11 |

  - 每折训练行恒为 `16,000 + 2×remaining_d_rows`；留出鼓手不出现在 `train_record_ids/train_record_indices/train_overlay_seeds`，也不出现在惩罚 delta 的 `segment_id`；每折 `fold_models.csv` 记录 3 个模型的 center/bias/weights 哈希、残差（均 <1e-6）、零惩罚复原折内 mixed06、三旋律列与折内 mixed06 逐位一致；折 center/bias 均不同于 45 全训练值。`raw/fold_data.csv` 另验证 `P_fold = P_full − P_heldout`（最大绝对差 ≤9.46e-11）。专项单测另用合成数据复验：修改留出鼓手两段不改变折模型，且折模型不等于全量拟合。
- **阈值校准**：每折三个折内模型只对**该折留出鼓手的 X 随机叠加特征**打分；参考取**原始 MIDI 音符**（`groove_eval.references`，36/38/40/37/46/26/42/22/44，原毫秒时间）。按段独立使用 `voice_audio.peaks(scores, threshold)`（峰距 5 帧）与非空特征门控 `np.any(x[t])`，再用 41/`drum_retention.match_indices` 的 ±25 ms 含端点有序一对一匹配。合并三折六段（每模型 6 段）的参考/预测/TP；固定网格 `0.01, 0.02, …, 1.00`（100 档）。四鼓各族分别跨留出段汇总 F1 选阈值：逐族按精确整数比 `F1 = 2·TP / (reference + predicted)` 最大化该族汇总 F1，**并列用整数交叉相乘判等并取最大阈值**；参考数为 0 时保留旧阈值。真实数据中仅 `aligned/oh` 出现并列：`0.09` 与 `0.10` 同为 `20/165`，按规则取 `0.10`。
  - 每折每模型每留出段的原始特征哈希、全 7 列/四鼓列/逐族连续分数哈希在 `raw/calibration_scores.csv`（18 行）；`raw/fold_models.csv` 另记每折每模型两留出段拼接分数哈希。完整 100 档网格见 `raw/calibration_fold_grid.csv`（3,600 行，逐折）与 `raw/calibration_grid.csv`（1,200 行，三折六段合并，含 `f1_exact_num/f1_exact_den/reference_empty/denominator_empty/eligible_for_selection/best_exact_f1/selected`）。选值与并列明细在 `raw/calibration_selected.csv`；校准集上旧→新阈值的变化在 `raw/calibration_contrast.csv`。

| 模型 | 族 | 旧阈值 | 校准阈值 | 合并预测 | TP | FP | FN | F1 | 并列档数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mixed06` | kick | 0.19 | 0.16 | 329 | 286 | 43 | 84 | 0.818312 | 1 |
| `mixed06` | snare | 0.18 | 0.13 | 447 | 300 | 147 | 226 | 0.616650 | 1 |
| `mixed06` | oh | 0.22 | 0.10 | 233 | 15 | 218 | 34 | 0.106383 | 1 |
| `mixed06` | ch | 0.17 | 0.08 | 646 | 103 | 543 | 137 | 0.232506 | 1 |
| `aligned` | kick | 0.19 | 0.13 | 379 | 322 | 57 | 48 | 0.859813 | 1 |
| `aligned` | snare | 0.18 | 0.12 | 388 | 282 | 106 | 244 | 0.617068 | 1 |
| `aligned` | oh | 0.22 | 0.10 | 116 | 10 | 106 | 39 | 0.121212 | 2 |
| `aligned` | ch | 0.17 | 0.07 | 577 | 94 | 483 | 146 | 0.230110 | 1 |
| `mismatch` | kick | 0.19 | 0.10 | 416 | 294 | 122 | 76 | 0.748092 | 1 |
| `mismatch` | snare | 0.18 | 0.10 | 423 | 260 | 163 | 266 | 0.547945 | 1 |
| `mismatch` | oh | 0.22 | 0.09 | 145 | 11 | 134 | 38 | 0.113402 | 1 |
| `mismatch` | ch | 0.17 | 0.06 | 733 | 103 | 630 | 137 | 0.211716 | 1 |

  - 六段留出 X 合并参考数：kick 370、snare 526、oh 49、ch 240。所有模型四鼓阈值均下调；将选定/旧阈值代回同一留出校准池（三折六段 X，1,185 个参考）的四鼓微 F1 分别为 `mixed06` 0.520908→0.495775、`aligned` 0.441710→0.535350、`mismatch` 0.194381→0.460372；这是**逐族校准后的留出折诊断**（逐族 F1 最大化不等于四鼓微 F1 最大化），不是独立验证。
- **最终模型冻结**：最终权重/中心/偏置固定为 45 三个全训练模型（45 `build/recompute-1/recompute-2` 逐字节验证），只替换 kick/snare/oh/ch 四个阈值（索引 3–6）；bass/piano/lead 权重与阈值逐位不变。`raw/freeze_manifest.json`（14,288 B，SHA-256 `2ffeaf5d...8e4664e`）在校准数据、最终模型文件与全部预测试校准明细写出后**先写入磁盘**；随后才调用 `drum_retention.collect_inputs` 读取已见测试音频，`raw/models.csv`/`raw/model_arrays.csv` 在推理后重算模型哈希不变。冻结清单不含测试段 id、测试输入或路径时间戳。

## 2. 已见六段测试结果（±25 ms，X = D+T = 41 的 DT 输入）

- **原阈值逐项复原 45**：原始阈值变体的 `drum_consistency.csv` 105/105 行逐字段等于 45 快照；预测 1,616 行、匹配 1,412 行、参考事件 1,632 行、门控 54 行、混音索引 1,632 行与 45 原始明细逐行逐字段一致；`first_time_7ka.csv` 原变体 42/42 行等于 45 原始表，`mixed06` 14/14 行等于 06 基线（`raw/gates/inputs/reference_events/mix_index_changes` 均复核），测试输入 6 行与 45 `raw/inputs.csv` 一致。
- **四鼓微平均主表（TOTAL，544 参考；X=DT）**：`原/校准`列为阈值变体；`共同保留`固定分母为 45 `mixed06` 原始 D 命中 337；自保留列仅供对照，**不以自保留率替代共同分母**。

| 阈值变体 | 模型 | D TP/FP/FN | D F1 | X TP/FP/FN | X P | X R | X F1 | 固定 337 共同命中 | 固定 337 保留率 | 自保留率 | T 鼓误报 |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `original45` | `mixed06` | 337/45/207 | 0.727862 | 231/40/313 | 0.852399 | 0.424632 | 0.566871 | 231/337 | 0.685460 | 0.685460 | 90 |
| `original45` | `aligned` | 297/20/247 | 0.689895 | 205/5/339 | 0.976190 | 0.376838 | 0.543767 | 205/337 | 0.608309 | 0.686869 | 14 |
| `original45` | `mismatch` | 223/1/321 | 0.580729 | 108/0/436 | 1.000000 | 0.198529 | 0.331288 | 108/337 | 0.320475 | 0.479821 | 0 |
| `calibrated49` | `mixed06` | 408/248/136 | 0.680000 | 324/552/220 | 0.369863 | 0.595588 | 0.456338 | 288/337 | 0.854599 | 0.752451 | 1,029 |
| `calibrated49` | `aligned` | 402/187/142 | 0.709620 | 318/427/226 | 0.426846 | 0.584559 | 0.493406 | 289/337 | 0.857567 | 0.756219 | 781 |
| `calibrated49` | `mismatch` | 398/193/146 | 0.701322 | 320/495/224 | 0.392638 | 0.588235 | 0.470935 | 287/337 | 0.851632 | 0.758794 | 975 |

  - **主对照**：校准后 `aligned − mixed06` 的 X 四鼓 F1 = 0.493406 − 0.456338 = **+0.037067713**；原阈值下同一对照 = 0.543767 − 0.566871 = **−0.023104588**。二者之差（配对训练与校准的差异交互）= **+0.060172301**。但**校准后两者绝对 F1 都低于原阈值 mixed06 的 0.566871，也低于原阈值 aligned 的 0.543767**；不能把排序翻转说成整体识别提升。
  - **各自相对原阈值的变化（X=DT）**：`mixed06` TP/FP/FN 231/40/313→324/552/220，F1 **−0.110533**；`aligned` 205/5/339→318/427/226，F1 **−0.050361**；`mismatch` 108/0/436→320/495/224，F1 **+0.139646**。D 四鼓 F1 变化分别为 `mixed06` −0.047862、`aligned` +0.019725、`mismatch` +0.120592。校准收益/损失完全来自降低阈值后 TP 与 FP 同时大增，`mismatch` 相对原阈值的 F1 上升也不是配对惩罚在原阈值下的收益。
  - **对 45 `mixed06` 原 X 的得失与固定 337**：对照为 45 `mixed06` 原阈值 X（DT）命中 231（全部属于其 D 命中 337）。校准 `mixed06/aligned/mismatch` 的全参考 X 救回 **93/87/89**、丢失 **0/0/0**（全参考 X TP 324/318/320）；在固定 337 共同分母上，共同命中 **288/289/287**（共同救回 57/58/56、共同丢失 0/0/0），固定 337 保留率 **0.854599/0.857567/0.851632**，相对 45 原对齐 0.608309、原错配 0.320475 上升。自保留率 0.752451/0.756219/0.758794 使用各自缩小的 D 分母，不用于替代固定 337；逐参考闭合见 `raw/reference_events.csv` 与 `raw/mix_index_changes.csv`。
  - **逐族（校准 `calibrated49`，TOTAL，X）**：ΔF1 为相对同模型原阈值同族；`oh` 的固定 337 共同分母为 0（45 原 `mixed06` 的 `oh` D 命中为 0），保留率留空。

| 模型 | 族 | X TP/FP/FN | X P | X R | X F1 | ΔF1 | 固定共同命中/分母 |
|---|---|---|---:|---:|---:|---:|---:|
| `mixed06` | kick | 119/35/22 | 0.772727 | 0.843972 | 0.806780 | −0.024681 | 119/138 |
| `mixed06` | snare | 109/65/68 | 0.626437 | 0.615819 | 0.621083 | −0.065049 | 103/119 |
| `mixed06` | oh | 3/151/10 | 0.019481 | 0.230769 | 0.035928 | +0.035928 | 0/0 |
| `mixed06` | ch | 93/301/120 | 0.236041 | 0.436620 | 0.306425 | +0.107191 | 66/80 |
| `aligned` | kick | 120/42/21 | 0.740741 | 0.851064 | 0.792079 | −0.037189 | 120/138 |
| `aligned` | snare | 106/43/71 | 0.711409 | 0.598870 | 0.650307 | −0.018838 | 102/119 |
| `aligned` | oh | 2/69/11 | 0.028169 | 0.153846 | 0.047619 | +0.047619 | 0/0 |
| `aligned` | ch | 90/273/123 | 0.247934 | 0.422535 | 0.312500 | +0.197456 | 67/80 |
| `mismatch` | kick | 121/49/20 | 0.711765 | 0.858156 | 0.778135 | +0.336146 | 121/138 |
| `mismatch` | snare | 107/62/70 | 0.633136 | 0.604520 | 0.618497 | +0.081307 | 101/119 |
| `mismatch` | oh | 3/78/10 | 0.037037 | 0.230769 | 0.063830 | +0.063830 | 0/0 |
| `mismatch` | ch | 89/306/124 | 0.225316 | 0.417840 | 0.292763 | +0.264985 | 65/80 |

  - **逐段（校准 `calibrated49`，drums4，X）**：ΔF1 为相对同模型原阈值同段；`共同命中/分母` 为固定 45 D 命中分母；`T 误报` 为该段 T 输入的四鼓预测数；T 无鼓参考，全部计误报且不扣 D+X 的 TP/FP。

| 模型 | 段 | X TP/FP/FN | X P | X R | X F1 | ΔF1 | 固定共同命中/分母 | T 误报 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `mixed06` | drummer1/eval_session/1 | 65/62/73 | 0.511811 | 0.471014 | 0.490566 | −0.027952 | 50/64 | 155 |
| `mixed06` | drummer3/session1/11 | 37/141/0 | 0.207865 | 1.000000 | 0.344186 | −0.436302 | 37/37 | 155 |
| `mixed06` | drummer5/eval_session/7 | 57/89/72 | 0.390411 | 0.441860 | 0.414545 | −0.026133 | 51/62 | 209 |
| `mixed06` | drummer7/eval_session/1 | 37/62/27 | 0.373737 | 0.578125 | 0.453988 | −0.106012 | 36/50 | 200 |
| `mixed06` | drummer8/eval_session/7 | 80/78/19 | 0.506329 | 0.808081 | 0.622568 | +0.011457 | 75/78 | 155 |
| `mixed06` | drummer9/session1/7 | 48/120/29 | 0.285714 | 0.623377 | 0.391837 | −0.242310 | 39/46 | 155 |
| `aligned` | drummer1/eval_session/1 | 65/45/73 | 0.590909 | 0.471014 | 0.524194 | +0.000129 | 50/64 | 111 |
| `aligned` | drummer3/session1/11 | 37/116/0 | 0.241830 | 1.000000 | 0.389474 | −0.476198 | 37/37 | 111 |
| `aligned` | drummer5/eval_session/7 | 57/75/72 | 0.431818 | 0.441860 | 0.436782 | +0.092833 | 53/62 | 171 |
| `aligned` | drummer7/eval_session/1 | 35/53/29 | 0.397727 | 0.546875 | 0.460526 | −0.016746 | 35/50 | 166 |
| `aligned` | drummer8/eval_session/7 | 79/56/20 | 0.585185 | 0.797980 | 0.675214 | +0.089499 | 75/78 | 111 |
| `aligned` | drummer9/session1/7 | 45/82/32 | 0.354331 | 0.584416 | 0.441176 | −0.219693 | 39/46 | 111 |
| `mismatch` | drummer1/eval_session/1 | 65/59/73 | 0.524194 | 0.471014 | 0.496183 | +0.129319 | 50/64 | 141 |
| `mismatch` | drummer3/session1/11 | 35/127/2 | 0.216049 | 0.945946 | 0.351759 | +0.072689 | 35/37 | 141 |
| `mismatch` | drummer5/eval_session/7 | 60/81/69 | 0.425532 | 0.465116 | 0.444444 | +0.211568 | 54/62 | 210 |
| `mismatch` | drummer7/eval_session/1 | 36/63/28 | 0.363636 | 0.562500 | 0.441718 | +0.195142 | 36/50 | 201 |
| `mismatch` | drummer8/eval_session/7 | 78/65/21 | 0.545455 | 0.787879 | 0.644628 | +0.122240 | 73/78 | 141 |
| `mismatch` | drummer9/session1/7 | 46/100/31 | 0.315068 | 0.597403 | 0.412556 | +0.182671 | 39/46 | 141 |

- **T 纯旋律负对照**：校准使 T 四鼓误报从原 90/14/0 暴增到 **1,029/781/975**（按 kick/snare/oh/ch = `mixed06` 27/175/327/500、`aligned` 31/123/146/481、`mismatch` 51/183/196/545），巧合命中 79/66/82、与 D+X 命中重叠 59/49/59；这些都不从 D+X 的 TP/FP 扣除。开镲 `oh` 虽从 0 命中变为 D+X 3/2/3、D 均 0，但 X FP 151/69/78，精确率仅 0.019/0.028/0.037，仍是很差的检测。
- **FirstTime7KA（±25 ms，四鼓；三旋律族未变）**：原阈值 `mixed06` 14/14 行逐项等于 06 基线；校准后 `mixed06` 仅 6/14 行等于 06（bass/piano/lead 6 行仍全等，四鼓 8 行改变）；三个校准模型的三旋律族全部与原阈值/06 逐行相同。四鼓命中/预测与 F1：

| 模型 | 族 | 原命中/预测 | 原 F1 | 校准命中/预测 | 校准 F1 | 校准 FP |
|---|---|---:|---:|---:|---:|---:|
| `mixed06` | kick | 109/114 | 0.848249 | 128/157 | 0.853333 | 29 |
| `mixed06` | snare | 62/140 | 0.604878 | 65/315 | 0.342105 | 250 |
| `mixed06` | oh | 117/117 | 0.847826 | 159/351 | 0.623529 | 192 |
| `mixed06` | ch | 110/143 | 0.337942 | 403/682 | 0.677311 | 279 |
| `aligned` | kick | 62/63 | 0.601942 | 129/170 | 0.824281 | 41 |
| `aligned` | snare | 58/90 | 0.748387 | 64/270 | 0.382090 | 206 |
| `aligned` | oh | 85/85 | 0.696721 | 159/256 | 0.766265 | 97 |
| `aligned` | ch | 53/57 | 0.187611 | 392/660 | 0.671233 | 268 |
| `mismatch` | kick | 52/52 | 0.533333 | 143/236 | 0.754617 | 93 |
| `mismatch` | snare | 52/63 | 0.812500 | 65/297 | 0.359116 | 232 |
| `mismatch` | oh | 80/80 | 0.669456 | 159/281 | 0.722727 | 122 |
| `mismatch` | ch | 38/39 | 0.138940 | 417/707 | 0.686420 | 290 |

  - 校准后 `aligned`/`mismatch` 的 kick/oh/ch F1 上升，`mixed06` 的 kick/ch 略升但 oh 由 0.847826 降至 0.623529；三个模型 snare F1 均明显下降（`mixed06` 0.604878→0.342105、`aligned` 0.748387→0.382090、`mismatch` 0.812500→0.359116）。四鼓预测数普遍从 114/140/117/143 等增至 157–707，误报增幅远大于命中增幅；四分音符/±50 ms 行见 `raw/first_time_7ka.csv`（84 行 = 2 变体×3 模型×7 族×2 容差）。
- **闭开镲失败例**（校准变体，`raw/failures.csv` 9 行，确定性规则取最差段/族格首例）：校准后其 231 个 45 原 `mixed06` X 命中无一丢失（全参考与固定 337 共同丢失均 0），故闭镲失败例是仍存在的 D→D+X 自身丢失与漏检；开镲仍是零 D 命中、低 X 精确率与大量漏检。

| 规则 | 模型 | 段 | 族 | ref | 参考 ms | 45 基线 D/X | 校准 D/X | 段族参考/DTP/DX TP/共同丢失 | 说明 |
|---|---|---|---|---:|---:|---|---|---|---|---|
| `calibrated_own_lost_worst_hat_cell` | `mixed06` | drummer1/eval_session/1 | ch | 0 | 403.985871 | 0/0 | 1/0 | 62/26/14/0 | 该格 D→D+X 丢失 18 个 ch 参考 |
| `calibrated_dt_fn_worst_hat_cell` | `mixed06` | drummer1/eval_session/1 | ch | 0 | 403.985871 | 0/0 | 1/0 | 62/26/14/0 | 该格漏检 48 个 ch 参考 |
| `calibrated_dt_fn_worst_hat_cell` | `mixed06` | drummer9/session1/7 | oh | 0 | 31.25 | 0/0 | 0/0 | 12/0/3/0 | 该格漏检 9 个 oh 参考 |
| `calibrated_own_lost_worst_hat_cell` | `aligned` | drummer1/eval_session/1 | ch | 0 | 403.985871 | 0/0 | 1/0 | 62/24/14/0 | 该格 D→D+X 丢失 16 个 ch 参考 |
| `calibrated_dt_fn_worst_hat_cell` | `aligned` | drummer1/eval_session/1 | ch | 0 | 403.985871 | 0/0 | 1/0 | 62/24/14/0 | 该格漏检 48 个 ch 参考 |
| `calibrated_dt_fn_worst_hat_cell` | `aligned` | drummer9/session1/7 | oh | 0 | 31.25 | 0/0 | 0/0 | 12/0/2/0 | 该格漏检 10 个 oh 参考 |
| `calibrated_own_lost_worst_hat_cell` | `mismatch` | drummer1/eval_session/1 | ch | 0 | 403.985871 | 0/0 | 1/0 | 62/26/14/0 | 该格 D→D+X 丢失 19 个 ch 参考 |
| `calibrated_dt_fn_worst_hat_cell` | `mismatch` | drummer1/eval_session/1 | ch | 0 | 403.985871 | 0/0 | 1/0 | 62/26/14/0 | 该格漏检 48 个 ch 参考 |
| `calibrated_dt_fn_worst_hat_cell` | `mismatch` | drummer9/session1/7 | oh | 0 | 31.25 | 0/0 | 0/0 | 12/0/3/0 | 该格漏检 9 个 oh 参考 |

## 3. 复算、测试、日志与产物

在项目根目录 PowerShell（先确认 `$d = Join-Path $env:TEMP 'auto-first-time-eval'` 下 `source.zip`、`groove`、`libs` 存在）：

```powershell
$d = Join-Path $env:TEMP 'auto-first-time-eval'
$env:PYTHONPATH = "$d\libs;research"
py -B research/drum_calibration.py --root "$d\groove" --archive "$d\source.zip" --out local/drum-calibration-49/build --snapshot research/data/drum_calibration.csv
py -B research/drum_calibration.py --root "$d\groove" --archive "$d\source.zip" --out local/drum-calibration-49/recompute-1
py -B research/drum_calibration.py --root "$d\groove" --archive "$d\source.zip" --out local/drum-calibration-49/recompute-2
py -B research/drum_calibration.py --compare local/drum-calibration-49/build local/drum-calibration-49/recompute-1 local/drum-calibration-49/recompute-2
py -B -m unittest discover -s research -p test_drum_calibration.py -v
py -B -m unittest discover -s research
py -B research/reproduce.py
```

- **主快照**：[`research/data/drum_calibration.csv`](data/drum_calibration.csv)，210 数据行，50,707 字节，SHA-256 `67b741a218c9fc4e1c536e0483c73f70d2791f33d49fe69cff4d29e8d07f21c9`；与 `build/`、`recompute-1/`、`recompute-2/` 三份输出逐字节一致。
- **模型**：`build/models/{mixed06,aligned,mismatch}.npz`（各 44,506 字节，SHA-256 分别 `c0779dea...3b85c`、`25433ac1...a4d3cdd`、`2c832259...1f2271`）；三份输出模型文件逐字节一致，数组逐项相等（`raw/model_arrays.csv` 比较 45 的 build/recompute-1/recompute-2：names/center/bias/weights/weights_melody/thresholds_melody 全等，仅四鼓阈值改变）。
- **本地明细**（`build/raw/`，`recompute-1/raw/`、`recompute-2/raw/` 逐字节一致）：`training_pairs.csv` 16、`fold_data.csv` 3、`fold_models.csv` 9、`calibration_scores.csv` 18、`calibration_fold_grid.csv` 3,600、`calibration_grid.csv` 1,200、`calibration_selected.csv` 12、`calibration_contrast.csv` 12、`inputs.csv` 6、`gates.csv` 108、`predictions.csv` 8,673、`matched_events.csv` 3,809、`reference_events.csv` 3,264、`mix_index_changes.csv` 3,264、`first_time_7ka.csv` 84、`failures.csv` 9、`models.csv` 3、`model_arrays.csv` 27、`freeze_manifest.json` 14,288 B。**实际退出码与日志**：构建 build.log（本地材料）（83.515 s，EXIT=0）；两次新路径重算 recompute-1.log（本地材料）（118.977 s，EXIT=0）、recompute-2.log（本地材料）（112.086 s，EXIT=0）；模型数组与 CSV/清单比对 recompute-compare.log（本地材料）（`RESULT=IDENTICAL`，EXIT=0）；专项 11 项通过 targeted-tests.log（本地材料）（23.363 s，EXIT=0）；`reproduce.py` reproduce.log（本地材料）（`OK - community, sections, pairs, corpus`，0.643 s，EXIT=0）；全量 full-unittest.log（本地材料） 386 项跑完 420.648 s，**385 项通过、1 项失败（EXIT=1）**：旧 45 测试 `test_drum_consistency.py::GuardAndRecomputeTests::test_guards_refuse_overwrite_and_protect_old_outputs` 第 582 行断言 README 长度等于 45 追加后的 9,126 字节，而本任务要求保留原字节末尾追加 49 链接后为 9,232 字节；写入范围不含旧测试，故未修改旧测试并保留失败日志。命令退出码与耗时汇总见 recompute-status.log（本地材料）。
- **专项覆盖**：复用 45 训练对逐字节一致；三折留出鼓手在拟合与惩罚两层均排除（真实折计数/哈希 + 合成数据扰动留出段不改变折模型）；精确整数并列取最大阈值（合成并列与真实 `aligned/oh` 0.09/0.10 并列）；无参考保留旧阈值；峰距 5 与非空门控；分段匹配/空分母；全网格逐折与合并闭合；冻结清单哈希/文件字节/无测试 id；45 快照与全部原始事件明细逐项复原；三旋律权重/阈值与 7KA 三旋律族不变；固定 337 共同分母与全参考闭合；防覆盖（含 47/48 与盲听目录保护）；三次重算逐字节一致；闭开镲失败例；45/49 README 追加窗口哈希/链接片段正反例（内存 mock，10/10）。
- **README 追加**：原 9,126 字节（SHA-256 `5c1f0987...4b663cc`）末尾追加 106 字节（`\r\n49 训练鼓手留出阈值校准：配对惩罚与共同分母复测（本地材料）`）后为 9,232 字节（SHA-256 `17cad141...b889b`），`prefix_preserved 1`（readme-append.log（本地材料））。
- **README 回归修复、保护方式与复跑（2026-12-19）**：45 与 49 专项断言不再要求 README 永久等于 9,126/9,232 字节。现保护方式为从各自 `logs/readme-append.log` 读取 `readme_before_bytes`/`readme_after_bytes` 与追加前后 SHA-256，校验 `after_bytes > before_bytes`、`len(README) >= after_bytes`、当前 `README[:after_bytes]` 与 `README[:before_bytes]` 的 SHA-256 分别等于追加后/追加前哈希，并校验追加窗口 `README[before_bytes:after_bytes]` 以对应 45/49 链接片段结尾；后续研究可在 `after_bytes` 之后继续追加。旧失败日志 logs/full-unittest.log（本地材料）（386 项中 385 通过、45 旧测试 README 长度断言 1 项失败）原样保留为历史，本段复跑日志仅写入新目录 `readme-regression/`。
  - **专项 2 项**：`py -B -m unittest -v test_drum_consistency.GuardAndRecomputeTests.test_guards_refuse_overwrite_and_protect_old_outputs test_drum_calibration.LogAndReadmeTests`，`Ran 2 tests in 2.385s`、`OK`，EXIT=0（targeted-readme-tests.log（本地材料））。
  - **README 内存 mock 正反例**（readme_mock_check.py（本地材料））：仅替换 `Path.read_bytes` 对 README 的读取，不改磁盘文件。两项测试对当前 49 追加后 README（9,232 字节）及再追加后续后缀均通过；对原前缀篡改（偏移 10）、链接片段篡改（45/49 链接路径替换）与截断（45 为 9,125 字节、49 为 9,231 字节）均以 `AssertionError` 拒绝，10/10 符合预期，EXIT=0（readme-mock-check.log（本地材料））。
  - **全量复跑（项目规则命令，仅设 `PYTHONPATH`，未设 `OPENBLAS_NUM_THREADS`）**：`py -B -m unittest discover -s research`，`Ran 386 tests in 440.196s`、`OK`，EXIT=0（full-unittest-no-openblas-env.log（本地材料））。
  - **附加 `OPENBLAS_NUM_THREADS=1` 的全量复跑**：`Ran 386 tests in 328.445s`，**FAILED (failures=1)**、385 项通过，EXIT=1（full-unittest.log（本地材料））；唯一失败为既有 36 号测试 `test_paired_voice_fit.RealRecomputeTests.test_repeated_real_recompute_arrays_csv_and_raw_closure` 第 501 行用 `np.array_equal` 比对 `mono.npz` 的 `weights` 与本地历史模型，未逐位相等，与 README 断言及 49 号改动无关；同一单测去掉 `OPENBLAS_NUM_THREADS` 后通过（1 test，80.330 s，EXIT=0；diag-paired36-no-openblas-env.log（本地材料））。未改测试、模型或旧件，失败日志原样保留。
  - **`reproduce.py`**：`OK - community, sections, pairs, corpus`（0.441 s，EXIT=0；readme-regression/reproduce.log（本地材料））。

实测退出码与结果（原始构建记录；README 回归复跑见上）：
- 专项 unittest：`test_drum_calibration.py` **11 项通过**（23.363 s，EXIT=0）。
- 历史全量 unittest（README 长度断言修复前）：`Ran 386 tests in 420.648s`，**FAILED (failures=1)**、385 项通过；唯一失败为 45 旧测试对 README 长度的 9,126 断言（49 按要求追加后为 9,232），非算法/数据/模型失败（EXIT=1，见旧日志 `logs/full-unittest.log`）。
- `reproduce.py`：`OK - community, sections, pairs, corpus`（0.643 s，EXIT=0）。
- README 回归后：专项 2 项通过、内存 mock 10/10 符合预期、规则命令全量 386 项通过（440.196 s）、`reproduce.py` 通过（0.441 s）；附加 `OPENBLAS_NUM_THREADS=1` 时全量 385 项通过、既有 36 号位级比较 1 项失败（EXIT=1，日志见上）。

## 4. 局限与风险

- **校准折不是独立验证**：三折留出只保证同一鼓手的不同演奏（两段）不进入该折拟合与惩罚；六段训练与六段测试均属同一 Groove 子集，7KA 旋律层与采样库也在 05–45 反复使用。留出折分数只用于选阈值，不是新曲/新鼓手/真人泛化证据；没有显著性检验或置信区间。
- **校准与配对训练贡献的边界**：原阈值下 `aligned−mixed06` 为 −0.023105，OOF 校准后为 +0.037068，且两者差异的交互为 +0.060172；但校准后两者的绝对 X 四鼓 F1（0.4934/0.4563）仍低于原阈值 mixed06（0.566871），`mismatch` 的校准 F1 上升（+0.139646）与配对惩罚原阈值下降（0.3313）方向相反。因此只能分开报告本数据上的阈值校准贡献与配对训练惩罚贡献，不能声称一致性惩罚或校准提升了整体识别。
- **假阳性与 7KA 代价**：阈值校准大幅降低四鼓阈值，测试 X FP 从 40/5/0 增至 552/427/495，T 鼓误报从 90/14/0 增至 1,029/781/975；7KA snare F1 三模型均大跌（如 `mixed06` 0.6049→0.3421），开镲精确率仅 0.019–0.037。共同分母 337 的保留率上升只说明对原 `mixed06` 已命中的参考救回更多，同时伴随大量新 FP；自保留率因各自 D 分母不同不能替代固定 337。
- **阈值/选择边界**：阈值网格固定 0.01–1.00（100 档），未做更细网格、校时或测试调参；校准目标是四鼓各族分别跨留出段汇总 F1 选阈值（逐族独立选使该族汇总 F1 最大的阈值，不以四鼓整体微 F1 最大化为目标），并非部署代价（误报/T 误报/7KA/听觉/可演奏性）优化。仅原立体声、±25 ms 主口径；±50 ms 和 T 仅作同口径回归/负对照。`mixed06` 原始阈值与 45 模型权重由冻结文件复原，三旋律列未改仅供对照，不代表它们在其他作品上更优。
- **产物与权限**：仅新增 `research/drum_calibration.py`、`research/test_drum_calibration.py`、`research/49-drum-calibration.md`、`research/data/drum_calibration.csv` 与 `local/drum-calibration-49/` 内模型/明细/日志/复算，并在 README 原字节末尾追加 49 链接；未改旧脚本、旧模型、45/41/06 快照、默认配置或规则；未读取 47、48 测试 K/标签或盲听资料，未联网、未提交、未外传原始曲包/Groove/第三方模型。
