# 27 · 四曲全曲等 RMS 电平对照与位移审计

## 目的、来源与口径

本号归档 [level_motion.py](level_motion.py) 与 [level_motion.csv](data/level_motion.csv)：沿用[第26号](26-external-motion.md)的共同参考位移口径，在 Muldjord 四曲 `armygeddon`、`chaos_god`、`internal_degeneration`、`mutilated_mime` 上比较原始电平公式与全曲等 RMS 增益匹配两种条件。四套权重沿用[第20号](20-target-frames.md)与[第21号](21-guitar-teacher.md)在训练曲拟合的冻结权重，外部四曲不参与训练、标准化或调参。模型推理只读普通立体声混音，分轨仅用于合成音频条件与重建参考，不读取谱面标签。

两条件的合成方式如下：

- `original`：原公式 `(guitar + backing) * .5`。
- `gain_matched`：吉他轨乘以 `rms(backing) / rms(guitar)` 使两分轨全曲 RMS 相等，再把合成混音整体缩放到原混音的全曲 RMS。全程使用 float64 浮点运算，不裁剪。

共同参考始终从未修改的原始单轨重建，不随条件变化。CSV 的 `original_relative_db = 20*log10(rms(guitar)/rms(backing))` 与 `guitar_gain = rms(backing)/rms(guitar)` 每曲各只有一组值；`gain_matched` 条件与 `guitar_gain` 列只作本轮候选分析，**未施加**到默认流程、引擎配置或生产路径。

原始表 [level_motion.csv](data/level_motion.csv) 共 192 行，等于四曲 × 两条件 × 四模型 × 两组 × 三变体（`original` 0 ms 与 `guitar` ±50 ms）。净响应按第26号口径先合并方向再逐曲等权：单曲 `[(changed_shifted - original_shifted)@-50 + (changed_shifted - original_shifted)@+50] / (2n) * 100`，合计取所含曲等权平均。`paired_both_directions` 要求同一参考在原位及正负两方向位移窗口都命中，正负两行只计一次；双向数/n 宏平均是逐曲 `双向数/n` 的等权平均，合计是 `Σ双向数 / Σn`；双向数/original_here 合计是 `Σ双向数 / Σ原位命中`，`original_here` 同样只计一次。两方向共享同一批参考与原路径，不是独立样本，只作描述性汇总。

四曲同属另一作者 Muldjord，且已在第20号评估过，本号仅是已看过外部曲目的探索性复测，不称为跨作者泛化证据、独立验证或人耳注意力标签。

## 四曲原始电平与候选吉他增益

| 歌曲 | n（guitar / backing） | original_relative_db | guitar_gain |
|---|---:|---:|---:|
| armygeddon | 315 / 317 | -5.4957 | 1.8827 |
| chaos_god | 316 / 316 | -6.8576 | 2.2023 |
| internal_degeneration | 323 / 323 | -4.9609 | 1.7703 |
| mutilated_mime | 308 / 307 | -0.1126 | 1.0130 |

独立原始音频 RMS 审计核对四曲分轨与全部 192 行，CSV 与归档的 `original_relative_db`、`guitar_gain` 最大绝对差均为 0；`guitar_gain` 与 `10^(-db/20)` 的相对误差不超过 `1.3e-16`。四曲吉他原始电平均低于伴奏，按曲等 RMS 匹配会把吉他放大约 1.01–2.20 倍；其中 `mutilated_mime` 原始相对电平仅 -0.11 dB，与另三曲的 -4.96 至 -6.86 dB 差异很大。下轮改用固定 -6 dB 的吉他相对衰减作对照，不再按曲求 RMS 增益。

## 两条件下 teacher 逐曲结果

下表均取 `source=guitar`，每格为 `净响应（百分点） / 双向数÷original_here`，括号内为每曲每组参考点数 `n`：

| 组 | 歌曲（n） | original | gain_matched |
|---|---|---:|---:|
| guitar_unique | armygeddon（315） | +6.19 / 3/42 | +7.78 / 8/48 |
| guitar_unique | chaos_god（316） | +3.01 / 3/49 | +9.49 / 14/63 |
| guitar_unique | internal_degeneration（323） | +5.57 / 2/45 | +10.53 / 12/57 |
| guitar_unique | mutilated_mime（308） | +20.45 / 34/88 | +20.45 / 34/88 |
| backing_unique | armygeddon（317） | -3.31 / 0/75 | -3.79 / 1/60 |
| backing_unique | chaos_god（316） | -0.16 / 0/82 | -2.22 / 2/55 |
| backing_unique | internal_degeneration（323） | +0.15 / 3/115 | -2.32 / 4/75 |
| backing_unique | mutilated_mime（307） | +2.12 / 2/96 | +2.12 / 2/96 |

`teacher` 在吉他独有组四曲合计从 +8.81 升至 **+12.06** 个百分点，双向数从 42 增至 68，双向数/n 从 3.33% 升至 5.39%，双向数/original_here 从 18.75% 升至 26.56%；另三曲净响应均上升（+6.19→+7.78、+3.01→+9.49、+5.57→+10.53），`mutilated_mime` 两条件完全相同（其增益仅 1.0130）。伴奏独有组 `teacher` 四曲合计从 -0.30 变为 **-1.55** 个百分点，方向仍为负，但双向数从 5 增至 9、双向数/original_here 从 1.36% 升至 3.15%，后者同时受原位分母 368→286 的影响。逐曲看伴奏组也多为负值，仅 `mutilated_mime` 不变为 +2.12。

## 两组四模型两条件汇总

以下两表分别覆盖吉他独有组与伴奏独有组、四模型、两条件、全四曲与去 `mutilated_mime`。每格保留 26 号口径的五项：`n`、净响应（百分点，2 位小数）、双向数/n 宏平均、双向数/n 合计、双向数/original_here。

表1 `guitar_unique`

| 条件 | 范围 | 模型 | n | 净响应 | 双向/n 宏平均 | 双向/n 合计 | 双向/original_here |
|---|---|---|---:|---:|---:|---:|---:|
| original | 全四曲 | frame | 1262 | +0.72 | 0.16% | 2/1262 = 0.16% | 2/117 = 1.71% |
| original | 全四曲 | displaced | 1262 | +2.11 | 0.56% | 7/1262 = 0.55% | 7/151 = 4.64% |
| original | 全四曲 | teacher | 1262 | +8.81 | 3.39% | 42/1262 = 3.33% | 42/224 = 18.75% |
| original | 全四曲 | muted_negative | 1262 | +2.09 | 1.67% | 21/1262 = 1.66% | 21/134 = 15.67% |
| original | 去 mutilated_mime | frame | 954 | +0.80 | 0.00% | 0/954 = 0.00% | 0/93 = 0.00% |
| original | 去 mutilated_mime | displaced | 954 | +1.84 | 0.32% | 3/954 = 0.31% | 3/125 = 2.40% |
| original | 去 mutilated_mime | teacher | 954 | +4.92 | 0.84% | 8/954 = 0.84% | 8/136 = 5.88% |
| original | 去 mutilated_mime | muted_negative | 954 | +1.92 | 1.14% | 11/954 = 1.15% | 11/101 = 10.89% |
| gain_matched | 全四曲 | frame | 1262 | +0.13 | 0.24% | 3/1262 = 0.24% | 3/129 = 2.33% |
| gain_matched | 全四曲 | displaced | 1262 | +3.40 | 1.35% | 17/1262 = 1.35% | 17/156 = 10.90% |
| gain_matched | 全四曲 | teacher | 1262 | +12.06 | 5.43% | 68/1262 = 5.39% | 68/256 = 26.56% |
| gain_matched | 全四曲 | muted_negative | 1262 | +2.56 | 2.22% | 28/1262 = 2.22% | 28/129 = 21.71% |
| gain_matched | 去 mutilated_mime | frame | 954 | +0.12 | 0.10% | 1/954 = 0.10% | 1/105 = 0.95% |
| gain_matched | 去 mutilated_mime | displaced | 954 | +3.67 | 1.37% | 13/954 = 1.36% | 13/130 = 10.00% |
| gain_matched | 去 mutilated_mime | teacher | 954 | +9.27 | 3.56% | 34/954 = 3.56% | 34/168 = 20.24% |
| gain_matched | 去 mutilated_mime | muted_negative | 954 | +2.50 | 1.88% | 18/954 = 1.89% | 18/95 = 18.95% |

表2 `backing_unique`

| 条件 | 范围 | 模型 | n | 净响应 | 双向/n 宏平均 | 双向/n 合计 | 双向/original_here |
|---|---|---|---:|---:|---:|---:|---:|
| original | 全四曲 | frame | 1263 | -0.48 | 0.24% | 3/1263 = 0.24% | 3/108 = 2.78% |
| original | 全四曲 | displaced | 1263 | +0.63 | 0.32% | 4/1263 = 0.32% | 4/123 = 3.25% |
| original | 全四曲 | teacher | 1263 | -0.30 | 0.40% | 5/1263 = 0.40% | 5/368 = 1.36% |
| original | 全四曲 | muted_negative | 1263 | -0.38 | 0.72% | 9/1263 = 0.71% | 9/219 = 4.11% |
| original | 去 mutilated_mime | frame | 956 | -0.10 | 0.21% | 2/956 = 0.21% | 2/81 = 2.47% |
| original | 去 mutilated_mime | displaced | 956 | +0.90 | 0.21% | 2/956 = 0.21% | 2/100 = 2.00% |
| original | 去 mutilated_mime | teacher | 956 | -1.11 | 0.31% | 3/956 = 0.31% | 3/272 = 1.10% |
| original | 去 mutilated_mime | muted_negative | 956 | -0.72 | 0.63% | 6/956 = 0.63% | 6/169 = 3.55% |
| gain_matched | 全四曲 | frame | 1263 | -0.32 | 0.24% | 3/1263 = 0.24% | 3/121 = 2.48% |
| gain_matched | 全四曲 | displaced | 1263 | +0.00 | 0.63% | 8/1263 = 0.63% | 8/95 = 8.42% |
| gain_matched | 全四曲 | teacher | 1263 | -1.55 | 0.71% | 9/1263 = 0.71% | 9/286 = 3.15% |
| gain_matched | 全四曲 | muted_negative | 1263 | -0.82 | 0.95% | 12/1263 = 0.95% | 12/192 = 6.25% |
| gain_matched | 去 mutilated_mime | frame | 956 | +0.06 | 0.21% | 2/956 = 0.21% | 2/94 = 2.13% |
| gain_matched | 去 mutilated_mime | displaced | 956 | +0.00 | 0.63% | 6/956 = 0.63% | 6/72 = 8.33% |
| gain_matched | 去 mutilated_mime | teacher | 956 | -2.77 | 0.73% | 7/956 = 0.73% | 7/190 = 3.68% |
| gain_matched | 去 mutilated_mime | muted_negative | 956 | -1.15 | 0.94% | 9/956 = 0.94% | 9/143 = 6.29% |

## 集中度、残余、反例与分母

**集中从 81% 降到 50%。** `teacher` 吉他独有组全四曲 42 个双向命中中 34 个来自 `mutilated_mime`，占 80.95%；等 RMS 匹配后双向数增至 68，该曲仍贡献 34 个，占比降至 50.00%。也就是说，等 RMS 后另三曲的双向数从 8 增至 34，集中问题有所稀释，但单曲贡献仍最大。

**残余 11.04% 对 3.56%。** `mutilated_mime` 自身 `teacher` 双向数/n 为 34/308 = 11.04%，两条件相同；剔除该曲后，原条件残余为 8/954 = 0.84%（净响应 +4.92），等 RMS 后为 34/954 = **3.56%**（净响应 +9.27）。原条件剔除后 `muted_negative` 双向数 11/954 = 1.15% 高于 `teacher` 的 8/954 = 0.84%；等 RMS 后 `teacher` 34/954 = 3.56% 高于 `muted_negative` 的 18/954 = 1.89%，残余计数排序反转。双向/original_here 的残余比为 `teacher` 34/168 = 20.24% 对 `muted_negative` 18/95 = 18.95%。

**`frame` 反例。** 等 RMS 并未让所有模型一致上升：吉他独有组 `frame` 净响应从全四曲 +0.72 降至 +0.13，去 `mutilated_mime` 从 +0.80 降至 +0.12；逐曲中 `internal_degeneration` 从 -0.93 进一步降至 -1.86 个百分点，双向仅 1/26，`armygeddon`、`chaos_god` 双向均为 0。伴奏独有组 `frame` 两条件分别为 -0.48 与 -0.32，亦为负。吉他组四曲净响应增幅分别为 `teacher` +3.26、`displaced` +1.29、`muted_negative` +0.47 个百分点，`frame` 下降 0.59 个百分点。

**非目标方向与计数分离。** 伴奏独有组是非目标对照：`teacher` 全四曲净响应 -0.30→-1.55 始终为负，双向数却 5→9、双向/original_here 1.36%→3.15%；`displaced` 全四曲净响应从 +0.63 变为约 +0.003（表内 +0.00），双向数从 4/123（3.25%）升至 8/95（8.42%）；`muted_negative` 等 RMS 后净响应 -0.82 却录得该组最多的 12 个双向命中（6.25%）。所以净响应方向与双向计数/原位命中比例不是同一指标，不能互相替代或合并成单一“跟随”结论。伴奏本身没有移动，负值不能直接判为跟随失败，也不能据此证明模型识别了吉他。

**原位分母变化。** `original_here` 合计在两条件间并不恒定：

| 组 | 模型 | original → gain_matched |
|---|---|---:|
| guitar_unique | frame | 117 → 129 |
| guitar_unique | displaced | 151 → 156 |
| guitar_unique | teacher | 224 → 256 |
| guitar_unique | muted_negative | 134 → 129 |
| backing_unique | frame | 108 → 121 |
| backing_unique | displaced | 123 → 95 |
| backing_unique | teacher | 368 → 286 |
| backing_unique | muted_negative | 219 → 192 |

`teacher` 吉他组双向数 42→68（+26）时原位分母 224→256（+32）；`teacher` 伴奏组双向数 5→9（+4）时原位分母 368→286（-82）。`mutilated_mime` 的 `teacher` 原位分母 88（吉他）/96（伴奏）两条件不变，另三曲则随条件变化。因此跨条件比较必须同时报告 `双向数/n`（分母固定为 1262 或 1263）与 `双向数/original_here`（分母随模型与条件变化），不能只看其中一个比例。

## 复算、哈希、测试与命令

冻结权重与输入归档的 SHA-256（审计记录 `local/level-audit-20261218-1836/provenance_hashes.log`）：

- 对照权重：`local/frame-validation/weights.npz` 与 `local/frame-external/weights.npz` 均为 `617d95cc95307e825faaec55643e0767bc02402a5ad8712884d814142d822431`（22018 字节）。
- 教师权重：`local/guitar-teacher/weights.npz` 与 `local/guitar-teacher-repeat/weights.npz` 均为 `9301c09d52ee13bc7d2a724ead41b019657862576ef27544efa73e2a162899ac`（22032 字节）。
- 外部原包 `local/muldjord.tar.gz`：`321c0f674d8d0d17981416eb46e030ef82b9420ac405febae753e66ed35468c7`（29359854 字节），与 [muldjord.py](muldjord.py) 中的 SHA 常量一致。
- 脚本与测试：`research/level_motion.py` `9e64b0b1da1eed501d4417939ca80683a7570319daaf91244df791eb0594296e`，`research/test_level_motion.py` `72a5b3dbdd4eeea78ada3344a206f016d4b88c8aa82ea1e33c4e78db09ad6f0f`。
- 数据：`research/data/level_motion.csv` `93c3da1385e440ec390a8d8e51697e24a7e77db01bae9104d5b26ff91d0b8f8f`（23630 字节，192 行，带 BOM UTF-8、LF），与审计复算 `local/level-audit-20261218-1836/repeat.csv` 字节相等；[external_motion.csv](data/external_motion.csv) `47706eb64561fd9fa16d9c03f634f79347e4420d0641d407f22a98998b95587d`，[motion_summary.csv](data/motion_summary.csv) `dee857f777affd08a7bb642726ec533e2139b004dd02cf03e61cc11a7f316391`。

审计结果：`local/level-audit-20261218-1836/audit_level_csv.stdout.log` 全部通过（退出码 0）：原始条件 96 行与归档 `external_motion.csv` 核对，64/64 吉他位移行与 32/32 未位移基线的五项自洽不变量全部匹配；40 行汇总与 26 号三张表全部匹配；独立原始音频 RMS 审计退出码 0，192 行 dB/增益无差异。全量单测 `py -B -m unittest discover -s research` 退出码 0，**245 项通过**；专项 `research.test_level_motion` 退出码 0，**8 项通过**（对应 `unittest_all.*`、`unittest_level_motion.*` 日志）；`research/reproduce.py` 退出码 0。相关回归 `unittest_related` 退出码 0（39 项通过）。

以下命令从项目根目录运行，使用既有临时依赖与冻结权重；输出写入唯一的新 CSV 路径，`level_motion.py` 会拒绝已存在文件或非 `.csv` 路径。复跑后核对 SHA-256 应与 `93c3da13…` 一致。

```powershell
$env:PYTHONPATH="$env:TEMP\auto-first-time-eval\libs;research"
$env:OPENBLAS_NUM_THREADS='1'
$out = Join-Path $env:TEMP ("level-motion-" + [guid]::NewGuid().ToString('N') + ".csv")
py -B research/level_motion.py local/muldjord.tar.gz local/frame-validation/weights.npz local/guitar-teacher/weights.npz "$out"
Get-FileHash "$out" -Algorithm SHA256
```

仅核对汇总、不重新计算音频时，可直接用 [level_motion.csv](data/level_motion.csv) 作为输入复算表中的各项计数与比率。

## 解释边界与下轮

- **等 RMS 不是感知等响度。** 全曲 RMS 匹配只控制波形总能量，忽略频率加权、人耳响度、动态与掩蔽，且不改变相对时间关系；它不能当作听感响度真值，也不能说明模型如何感知分轨。原电平行只记录候选增益，匹配条件实际施加了该增益，默认流程未变。
- **探索性代理限制。** 共同参考仍是两条单轨 flux 路径的差集代理，不是谱面标签、声部真值或真人注意力标签；邻近命中没有匹配波形、起音身份、音高或声部，不能称为吉他识别提升、声部准确率或注意力规律。四曲同作者且已看过，没有跨作者验证，没有收集真人听辨；本号不披露或推断任何盲听映射。
- **默认不变与下轮计划。** 冻结权重、默认连续性奖励 **0.15** 与现行方案均不改；时间路径求解中连续性奖励仍为 **0**。下轮按计划将吉他相对伴奏的全曲 RMS 比固定为 **-6 dB** 作对照，验证本轮等 RMS 条件下的集中度与残余变化是否只是按曲增益（尤其 `mutilated_mime` 的 1.0130 倍）带来的结果。
