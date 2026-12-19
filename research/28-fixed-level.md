# 28 · 四曲固定 0 dB / −6 dB 相对电平对照

## 目的、来源与口径

本号归档 [fixed_level.py](fixed_level.py)、[test_fixed_level.py](test_fixed_level.py) 与 [fixed_level.csv](data/fixed_level.csv)：沿用[第27号](27-level-motion.md)的全曲相对 RMS 设定和第26号的共同参考位移口径，在 Muldjord 四曲 `armygeddon`、`chaos_god`、`internal_degeneration`、`mutilated_mime` 上比较吉他相对伴奏目标电平 **0 dB** 与 **−6 dB**。四套权重继续使用[第20号](20-target-frames.md)与[第21号](21-guitar-teacher.md)在训练曲拟合的冻结权重，外部四曲不参与训练、标准化或调参；推理只读普通立体声混音，分轨只用于合成音频条件与重建原始共同参考。

两条件均为固定相对电平：

- 设 `g = rms(guitar)`、`b = rms(backing)`，吉他增益为 `(b / g) * 10^(target_db / 20)`，使吉他相对伴奏的全曲 RMS 比为 `target_db`。
- 混音按原路线由 `level_motion.condition_mix('gain_matched', ...)` 构造后整体缩放到原始混音 RMS；全部 float64 浮点运算，不裁剪。
- `target_db=0` 即第27号的 `gain_matched` 等 RMS 条件；`target_db=-6` 为同一基准下再把吉他压低 6 dB。
- 两种条件共用从原始单轨重建的共同参考，参考集不随条件重建。吉他独有与伴奏独有组分别评估，±15 ms 闭合窗口，吉他位移为 ±50 ms，单曲参考分母固定为 316 左右（四曲合计 guitar 1262、backing 1263）。

[fixed_level.csv](data/fixed_level.csv) 共 **128 行**（4 曲 × 4 模型 × 2 组 × 2 目标电平 × 2 位移方向，85 列）：8 个元数据列、8 个标准计数列、5 个跨电平双向字段和全部 64 个六位命中模式计数（`pattern_000000`–`pattern_111111`）。六位依次为 `(0 dB 原位, 0 dB −50 ms 位移, 0 dB +50 ms 位移, −6 dB 原位, −6 dB −50 ms 位移, −6 dB +50 ms 位移)`。`paired_both_directions` 按当前行的电平取对应双向数；五个跨电平字段 `bidir_0db`、`bidir_m6db`、`bidir_retained`、`bidir_lost`、`bidir_gained` 描述同曲同模型同组从 **0 dB 到 −6 dB** 的双向命中集合关系：保留 = 两电平均双向命中，丢失 = 0 dB 命中而 −6 dB 未命中，新增 = 0 dB 未命中而 −6 dB 命中；它们在每个 song/method/group 的四行中重复保存，不应把 −6 dB 行误读为反向转移。

净响应仍为单曲 `[(changed_shifted − original_shifted)@−50 + (changed_shifted − original_shifted)@+50] / (2n) × 100` 的四曲等权平均（百分点）。双向命中要求同一参考索引在**当前电平条件自身的未位移路径原位**、吉他提前 50 ms、吉他延后 50 ms 的位移窗口内都命中（±15 ms）；两方向共享同一批参考，不是独立重复。`双向/n` 的分母固定为 1262/1263，`双向/original_here` 中的 `original_here` 是当前电平条件未位移路径的原位命中数，分母随模型、条件与组变化。

四曲同属另一作者 Muldjord，已在第20号评估过；本号是探索性复测，不是跨作者泛化验证或独立测试。

## 四曲原始电平与固定增益

| 歌曲 | n（guitar / backing） | original_relative_db | 0 dB 增益 | −6 dB 增益 |
|---|---:|---:|---:|---:|
| armygeddon | 315 / 317 | −5.4957 | 1.8827 | 0.9436 |
| chaos_god | 316 / 316 | −6.8576 | 2.2023 | 1.1038 |
| internal_degeneration | 323 / 323 | −4.9609 | 1.7703 | 0.8872 |
| mutilated_mime | 308 / 307 | −0.1126 | 1.0130 | 0.5077 |

`actual_relative_db` 在 4 曲 × 2 目标电平的 8 个条件中与目标差不超过 `1e-9`（128 行中按浮点写出 `0`/`−6` 及极小舍入项）。`mutilated_mime` 原始相对电平仅 −0.11 dB，另三曲为 −4.96 至 −6.86 dB；按曲等 RMS 匹配会把四曲吉他分别放大 1.01–2.20 倍。0 dB 行的 `actual_gain` 与第27号 `guitar_gain` 完全一致，且 64/64 个位移行的计数和电平字段与第27号归档 `gain_matched` 吉他源逐字段相同；−6 dB 增益恰为对应 0 dB 增益的 `10^(-6/20)`。

## teacher 逐曲结果与集中度

下表取 `source=guitar` 的 `teacher`，格式为 `净响应（百分点） / 双向数 ÷ original_here`，括号内为该曲固定 `n`：

| 组 | 歌曲（n） | 0 dB | −6 dB |
|---|---|---:|---:|
| guitar_unique | armygeddon（315） | +7.78 / 8/48 | +4.92 / 1/37 |
| guitar_unique | chaos_god（316） | +9.49 / 14/63 | +2.37 / 2/43 |
| guitar_unique | internal_degeneration（323） | +10.53 / 12/57 | +4.64 / 3/43 |
| guitar_unique | mutilated_mime（308） | +20.45 / 34/88 | +12.34 / 11/72 |
| backing_unique | armygeddon（317） | −3.79 / 1/60 | −2.05 / 0/79 |
| backing_unique | chaos_god（316） | −2.22 / 2/55 | +0.16 / 0/82 |
| backing_unique | internal_degeneration（323） | −2.32 / 4/75 | −0.31 / 3/117 |
| backing_unique | mutilated_mime（307） | +2.12 / 2/96 | +0.00 / 0/130 |

`teacher` 在非目标伴奏独有组的四曲汇总：0 dB 净响应 **−1.55** 百分点、双向 **9/1263 = 0.71%**、双向/original_here **9/286 = 3.15%**；−6 dB 净响应 **−0.55** 百分点、双向 **3/1263 = 0.24%**、双向/original_here **3/408 = 0.74%**。0 dB 数据与第27号 `gain_matched` 列一致；第27号 `original` 列（−0.30 百分点、5/368）是另一条件，不在本表比较范围内。

`teacher` 在吉他独有组的四曲汇总：

- 0 dB：净响应 **+12.06** 百分点（第27号 `gain_matched` 基线），双向 **68/1262 = 5.39%**（逐曲宏平均 5.43%），双向/original_here **68/256 = 26.56%**。
- −6 dB：净响应 **+6.07** 百分点，双向 **17/1262 = 1.35%**（宏平均 1.36%），双向/original_here **17/195 = 8.72%**。
- 0→−6 dB：双向命中保留 **12**、丢失 **56**、新增 **5**（`12+56=68`，`12+5=17`）；四曲净响应分别下降 2.86、7.12、5.88、8.12 百分点，四曲等权平均下降 **5.99** 百分点。可见 −6 dB 下不是只有 `mutilated_mime` 变化，另三曲的净响应也都下降，且原有双向命中大面积丢失（56/68）。

集中度按 `mutilated_mime` 占全四曲吉他组双向命中的比例：

- 0 dB：**34/68 = 50.00%**；该曲双向/n = 34/308 = **11.04%**，另三曲合计 34/954 = **3.56%**，曲间比约 **3.10 倍**。
- −6 dB：**11/17 = 64.71%**；该曲双向/n = 11/308 = **3.57%**，另三曲合计 6/954 = **0.63%**，曲间比约 **5.68 倍**。逐曲 −6 dB 另三曲仅有 armygeddon 1、chaos_god 2、internal_degeneration 3 个双向命中。
- 剔除 `mutilated_mime` 后，`teacher` 0→−6 dB 的双向命中 34→6（净响应 +9.27→+3.98 百分点）；去掉该曲并没有让 −6 dB 条件恢复稳定跟随，反而绝对命中更少。`mutilated_mime` 的 0 dB 双向命中 34→11，仍有该曲最多的 11 个，说明“吉他相对伴奏压低 6 dB 后集中优势完全消失”不成立，但优势绝对量也明显缩小。

## 两组四模型两电平汇总

下表每格保留 `n`、净响应（百分点）、双向/n 宏平均（逐曲 `双向数/n` 等权）、双向/n 合计、双向/original_here。`n` 在两电平间不变。

表1 `guitar_unique`

| 模型 | 电平 | n | 净响应 | 双向/n 宏平均 | 双向/n 合计 | 双向/original_here |
|---|---|---:|---:|---:|---:|---:|
| frame | 0 dB | 1262 | +0.13 | 0.24% | 3/1262 = 0.24% | 3/129 = 2.33% |
| frame | −6 dB | 1262 | +0.37 | 0.00% | 0/1262 = 0.00% | 0/114 = 0.00% |
| displaced | 0 dB | 1262 | +3.40 | 1.35% | 17/1262 = 1.35% | 17/156 = 10.90% |
| displaced | −6 dB | 1262 | +1.42 | 0.32% | 4/1262 = 0.32% | 4/153 = 2.61% |
| teacher | 0 dB | 1262 | +12.06 | 5.43% | 68/1262 = 5.39% | 68/256 = 26.56% |
| teacher | −6 dB | 1262 | +6.07 | 1.36% | 17/1262 = 1.35% | 17/195 = 8.72% |
| muted_negative | 0 dB | 1262 | +2.56 | 2.22% | 28/1262 = 2.22% | 28/129 = 21.71% |
| muted_negative | −6 dB | 1262 | +1.38 | 1.35% | 17/1262 = 1.35% | 17/136 = 12.50% |

表2 `backing_unique`

| 模型 | 电平 | n | 净响应 | 双向/n 宏平均 | 双向/n 合计 | 双向/original_here |
|---|---|---:|---:|---:|---:|---:|
| frame | 0 dB | 1263 | −0.32 | 0.24% | 3/1263 = 0.24% | 3/121 = 2.48% |
| frame | −6 dB | 1263 | +0.33 | 0.24% | 3/1263 = 0.24% | 3/108 = 2.78% |
| displaced | 0 dB | 1263 | +0.00 | 0.63% | 8/1263 = 0.63% | 8/95 = 8.42% |
| displaced | −6 dB | 1263 | +1.03 | 0.24% | 3/1263 = 0.24% | 3/126 = 2.38% |
| teacher | 0 dB | 1263 | −1.55 | 0.71% | 9/1263 = 0.71% | 9/286 = 3.15% |
| teacher | −6 dB | 1263 | −0.55 | 0.23% | 3/1263 = 0.24% | 3/408 = 0.74% |
| muted_negative | 0 dB | 1263 | −0.82 | 0.95% | 12/1263 = 0.95% | 12/192 = 6.25% |
| muted_negative | −6 dB | 1263 | +0.04 | 0.39% | 5/1263 = 0.40% | 5/229 = 2.18% |

说明：`fixed_level.csv` 的 0 dB 条件就是第27号 `gain_matched`，表2与第27号按曲增益匹配列逐项一致；第27号 `original` 条件（如 `teacher` 伴奏组 −0.30 百分点、5/368）是另一电平条件，不能与本表的 0 dB 混用。

## 四模型电平变化概览

以下均取吉他独有组，展示固定 −6 dB 并非对所有模型同向降低：

| 模型 | 0 dB 净响应 | −6 dB 净响应 | 0 dB 双向（/original_here） | −6 dB 双向（/original_here） | 0→−6 dB 保留 / 丢失 / 新增 |
|---|---:|---:|---:|---:|---:|
| frame | +0.13 | +0.37 | 3/129 | 0/114 | 0 / 3 / 0 |
| displaced | +3.40 | +1.42 | 17/156 | 4/153 | 3 / 14 / 1 |
| teacher | +12.06 | +6.07 | 68/256 | 17/195 | 12 / 56 / 5 |
| muted_negative | +2.56 | +1.38 | 28/129 | 17/136 | 13 / 15 / 4 |

## 失败案例、非目标方向与分母

- **绝对跟随仍弱。** 即使 −6 dB 下 `teacher` 吉他组也只 17/1262 个双向命中；另三曲合计 6/954。`mutilated_mime` 仍贡献 11/17（64.71%），集中度比等 RMS 条件更高，不能把第27号的集中简单归因于 1.0130 倍按曲增益，也不能说固定 −6 dB 已恢复跨曲稳定跟随。
- **`muted_negative` 的计数赶上。** −6 dB 时 `teacher` 与 `muted_negative` 的吉他组双向数同为 **17/1262**；净响应分别为 +6.07 与 +1.38 百分点，`双向/original_here` 分别为 17/195 = 8.72% 与 17/136 = 12.50%。计数相等而净响应和原位分母不同，说明多指标不能互相替代，也不能仅凭双向数判断 teacher 一定优于负例模型。
- **`frame` 的反例。** 0 dB 吉他组净响应 +0.13 但双向 3/129；−6 dB 净响应反升到 +0.37，却双向 0/114。伴奏组从 −0.32/+0.33 变化且双向不变。低净响应或净响应变号不能单独解释为跟随成功。
- **伴奏参考组不是“负样本跟随率”。** 例如 `teacher` −6 dB 伴奏组双向 3/1263、净响应 −0.55，原位分母 408；0 dB 双向 9/286、净响应 −1.55。伴奏未移动，负净响应与双向计数含义不同，不能据此证明模型“识别了伴奏”或“没有识别伴奏”。
- **原位分母随条件变化。** 吉他组 `teacher` 原位命中 0→−6 dB 为 256→195，伴奏组为 286→408；`muted_negative` 吉他组 129→136、伴奏组 192→229。固定分母 `n` 与随条件变化的 `original_here` 必须同时报告。
- **转移不等于提升。** 0→−6 dB 下 `teacher` 吉他组丢失 56、新增 5；`muted_negative` 保留 13、丢失 15、新增 4；`displaced` 保留 3、丢失 14、新增 1；`frame` 丢失 3、无新增。各模型并非一致地对电平变化单调反应，新增命中也不能自动解释为发现了新的真实吉他事件。

## 复算、哈希、测试与命令

审计目录：`local/fixed-level-20261218-1849-7c4a/`。

冻结输入与产物 SHA-256：

- 对照权重：`local/frame-validation/weights.npz` 与 `local/frame-external/weights.npz` 均为 `617d95cc95307e825faaec55643e0767bc02402a5ad8712884d814142d822431`（22018 字节）。
- 教师权重：`local/guitar-teacher/weights.npz` 与 `local/guitar-teacher-repeat/weights.npz` 均为 `9301c09d52ee13bc7d2a724ead41b019657862576ef27544efa73e2a162899ac`（22032 字节）。
- 外部原包 `local/muldjord.tar.gz`：`321c0f674d8d0d17981416eb46e030ef82b9420ac405febae753e66ed35468c7`（29359854 字节），与 [muldjord.py](muldjord.py) 的 SHA 常量一致。
- `research/fixed_level.py`：`47fa268166a39c373ac63044221a565f9572b1efea7ab6cd4c639f748184fa62`（32132 字节）。
- `research/test_fixed_level.py`：`82eea4b5d34d8af279240bbdfcbe85ab972137342f39ab367ecd41935d2f1e9b`（25423 字节）。
- `research/data/fixed_level.csv`：`21b25595e781d1d9fb2b0a4f50b6276d23a68da732196f6cecfe0470f33d6347`（35002 字节，128 行，带 BOM UTF-8、LF），与独立复算 `local/fixed-level-20261218-1849-7c4a/repeat/fixed_level.csv` 字节相等。
- 逐参考 `local/fixed-level-20261218-1849-7c4a/references.csv`：`8dae21bfd89cdff821fea88d9c42289f52c595e0929cf8b4efe9c841102ab1b6`（797157 字节，10100 行），与 `repeat/references.csv` 字节相等。
- 独立审计脚本 `local/fixed-level-20261218-1849-7c4a/independent_audit.py`：`249e94bfe22e857b0de29a266b47438fd30a245a263fe6f558e1d0ac579f66ad`。

独立审计结果（`local/fixed-level-20261218-1849-7c4a/independent_audit.stdout.log`，退出码 0）：

- 128 行键完整唯一，8 个计数、64 个模式、5 个跨电平字段逐参考聚合 **0 mismatch**（共 32 个模型×组×曲组、10100 条参考行）；
- 128 行全部与逐参考标记聚合结果一致；`retained+lost=bidir_0db`、`retained+gained=bidir_-6db` 在 8 个组×模型单元全部成立；
- 0 dB 的 64 个吉他位移行与第27号 `gain_matched` 逐字段一致，`zero_db_matches_27_gain_matched_summary=8/8`（净响应与双向计数逐曲汇总）。

测试与复算（均使用既有临时依赖 `$env:TEMP\auto-first-time-eval\libs`，`OPENBLAS_NUM_THREADS=1`）：

- `py -B research/fixed_level.py local/muldjord.tar.gz local/frame-validation/weights.npz local/guitar-teacher/weights.npz local/fixed-level-20261218-1849-7c4a/repeat/fixed_level.csv local/fixed-level-20261218-1849-7c4a/repeat/references.csv`：退出码 0，写出 128 行；两份 CSV 与归档逐字节相等；
- 专项 `py -B -m unittest discover -s research -p test_fixed_level.py -v`（对应 `local/fixed-level-20261218-1849-7c4a/unittest_fixed_level.stderr.log`）：**7 项通过**；
- 全量 `py -B -m unittest discover -s research`：**252 项通过**（`unittest_all.stderr.log`）；
- `py -B research/reproduce.py`：退出码 0（`reproduce.stdout.log`）；
- 独立审计重跑：退出码 0，`PASS: independent fixed-level audit and metrics complete`。

使用新路径复算的命令（`fixed_level.py` 拒绝覆盖已存在文件，必须同时给出汇总和逐参考两个新 CSV）：

```powershell
$env:PYTHONPATH="$env:TEMP\auto-first-time-eval\libs;research"
$env:OPENBLAS_NUM_THREADS='1'
$out = Join-Path $env:TEMP ("fixed-level-" + [guid]::NewGuid().ToString('N') + ".csv")
$refs = Join-Path $env:TEMP ("fixed-level-refs-" + [guid]::NewGuid().ToString('N') + ".csv")
py -B research/fixed_level.py local/muldjord.tar.gz local/frame-validation/weights.npz local/guitar-teacher/weights.npz "$out" "$refs"
Get-FileHash "$out","$refs" -Algorithm SHA256
```

仅核对汇总和审计指标、不重算音频时，可直接运行：

```powershell
py -B local/fixed-level-20261218-1849-7c4a/independent_audit.py research/data/fixed_level.csv local/fixed-level-20261218-1849-7c4a/references.csv research/data/level_motion.csv
```

## 解释边界与下轮

- **只控制全曲相对 RMS。** 固定 −6 dB 仍是整曲电平均值，不代表局部声部能量、频率加权响度、动态、掩蔽、音色、立体声位置、节奏同步或乐句重复得到控制或等价；不能把 0 / −6 dB 的差别当作人耳感知差异或模型“听觉注意力”的度量。
- **参考是代理。** 共同参考由两条单轨 flux 路径的差集构成，不是真实声部标注、谱面标签或真人注意选择；±15 ms 邻近命中未匹配起音身份、音高、波形或节奏型，不能称为准确识别吉他。
- **无跨作者/独立验证。** Muldjord 四曲同作者且已参与第20号以来多轮探索复测；本号只能说明冻结模型在已见外部曲目上的电平敏感性，不能宣称泛化或因果规律。
- **默认不变。** 冻结权重、现行默认连续性奖励 **0.15** 和原方案均不改；时间路径求解的连续性奖励仍为 0。本号仅作诊断性条件对照，不施加按曲固定增益到生产流程。
- **后续方向。** 本轮已区分：固定 −6 dB 同时降低全四曲绝对响应，`mutilated_mime` 仍占 −6 dB 双向数的 64.71%，但 `teacher` 与 `muted_negative` 在吉他组总双向数上同为 17；下一步应优先分析单曲集中背后的局部能量、频带掩蔽、瞬态与节奏结构差异，而不是继续只调整体电平或把同一四曲重复包装为独立测试集。
