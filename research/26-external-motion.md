# 26 · 四曲共同参考位移复测与逐曲剔除

## 目的、来源与口径

本号归档 [external_motion.py](external_motion.py) 在 Muldjord 四曲 `armygeddon`、`chaos_god`、`internal_degeneration`、`mutilated_mime` 上的共同参考位移结果，以及按 `source=guitar` 汇总的逐曲与留一分析。实验沿用[第25号](25-common-motion.md)的共同参考口径：两套参考仍由两条单轨 flux 路径构造并剔除首尾各 1 秒，只是参考代理，不是谱面标签、声部真值或人耳注意力标签。

四套权重沿用[第20号](20-target-frames.md)与[第21号](21-guitar-teacher.md)在训练曲拟合的冻结权重，外部四曲不参与训练、标准化或调参；模型推理只读普通立体声混音，分轨仅用于构造参考与位移诊断混音，不读谱面标签。四曲同属另一作者 Muldjord，且已在第20号评估过，故本次仅是已看过外部曲目的探索性复测，不把它称为跨作者泛化证据或独立验证。

原始表 [external_motion.csv](data/external_motion.csv) 共 192 行，等于四曲 × 四模型 × 两组 × 三来源 × 两方向的完整键网格。汇总脚本 [motion_summary.py](motion_summary.py) 核对 192 个唯一键、每曲每组分母在各模型/来源/方向间一致，以及正负两行中 `paired_both_directions` 与 `original_here` 一致；输出 [motion_summary.csv](data/motion_summary.csv) 共 40 行（四模型 × 两组 × 全四曲及依次排除四曲）。

口径如下：`n` 是每曲每组的参考点数，吉他独有的四曲合计分母为 `n=1262`（逐曲 315、316、323、308），伴奏独有合计为 `n=1263`（317、316、323、307）。净响应先按方向合并，再逐曲等权，即单曲 `[(changed_shifted-original_shifted)@-50 + (changed_shifted-original_shifted)@+50]/(2n)×100`，范围集合取所含曲的等权平均。`paired_both_directions` 要求同一参考在原位及正负两方向位移窗口都命中；该数在正负两行重复出现，本文只计一次。双向数/n 的宏平均是逐曲 `双向数/n` 的等权平均，合计是 `Σ双向数/Σn`；双向数/original_here 合计是 `Σ双向数/Σ原位命中`，其中 `original_here` 同样不重复计入。两方向仍共享同一批参考与原路径，不是独立样本，仅作描述性汇总，不作区间估计或显著性检验。

## 四曲逐曲结果

下表每格为 `净响应（百分点） / 双向数÷original_here`，两参考组均取 `source=guitar`：

| 组 | 歌曲（n） | frame | displaced | teacher | muted_negative |
|---|---|---:|---:|---:|---:|
| guitar_unique | armygeddon（315） | +2.86 / 0/35 | +3.02 / 1/40 | +6.19 / 3/42 | -0.32 / 1/30 |
| guitar_unique | chaos_god（316） | +0.47 / 0/32 | +1.58 / 2/36 | +3.01 / 3/49 | +2.06 / 3/32 |
| guitar_unique | internal_degeneration（323） | -0.93 / 0/26 | +0.93 / 0/49 | +5.57 / 2/45 | +4.02 / 7/39 |
| guitar_unique | mutilated_mime（308） | +0.49 / 2/24 | +2.92 / 4/26 | +20.45 / 34/88 | +2.60 / 10/33 |
| backing_unique | armygeddon（317） | +0.32 / 1/19 | +1.10 / 0/39 | -3.31 / 0/75 | +2.37 / 5/72 |
| backing_unique | chaos_god（316） | +0.79 / 1/27 | +2.22 / 1/42 | -0.16 / 0/82 | -2.22 / 1/41 |
| backing_unique | internal_degeneration（323） | -1.39 / 0/35 | -0.62 / 1/19 | +0.15 / 3/115 | -2.32 / 0/56 |
| backing_unique | mutilated_mime（307） | -1.63 / 1/27 | -0.16 / 2/23 | +2.12 / 2/96 | +0.65 / 3/50 |

吉他独有组四曲逐曲净响应大多为正，但 `mutilated_mime` 的 `teacher` 达 +20.45 个百分点，双向数 34/88，明显高于同组其余三曲（+3.01 至 +6.19 个百分点）；`frame` 在 `internal_degeneration` 为负，`muted_negative` 在 `armygeddon` 也为负。伴奏独有组四模型均无稳定正向模式，`teacher` 在四曲中的三曲为负或近零。

## 两参考组四曲合计

| 组 | 模型 | n | 净响应（百分点） | 双向数/n 宏平均 | 双向数/n 合计 | 双向数/original_here |
|---|---|---:|---:|---:|---:|---:|
| guitar_unique | frame | 1262 | +0.72 | 0.16% | 2/1262 = 0.16% | 2/117 = 1.71% |
| guitar_unique | displaced | 1262 | +2.11 | 0.56% | 7/1262 = 0.55% | 7/151 = 4.64% |
| guitar_unique | teacher | 1262 | **+8.81** | **3.39%** | **42/1262 = 3.33%** | **42/224 = 18.75%** |
| guitar_unique | muted_negative | 1262 | +2.09 | 1.67% | 21/1262 = 1.66% | 21/134 = 15.67% |
| backing_unique | frame | 1263 | -0.48 | 0.24% | 3/1263 = 0.24% | 3/108 = 2.78% |
| backing_unique | displaced | 1263 | +0.63 | 0.32% | 4/1263 = 0.32% | 4/123 = 3.25% |
| backing_unique | teacher | 1263 | **-0.30** | 0.40% | 5/1263 = 0.40% | 5/368 = 1.36% |
| backing_unique | muted_negative | 1263 | -0.38 | 0.72% | 9/1263 = 0.71% | 9/219 = 4.11% |

`teacher` 在吉他独有组的全四曲净响应为 **8.81 个百分点**，双向数/n 宏平均 3.39%、合计 **42/1262**（3.33%），双向数/original_here 为 **42/224**（18.75%）；`displaced` 与 `frame` 同组净响应仅 +2.11 与 +0.72 个百分点。伴奏独有组 `teacher` 净响应为 **-0.30 个百分点**，双向数/original_here 仅 5/368，说明该模型并未在两参考组中一致地偏向吉他独有响应，仍保留非目标响应。

## 逐曲剔除与失败案例

`teacher` 留一剔除结果如下（均取 `source=guitar`）：

| 组 | 排除曲 | n | 净响应（百分点） | 双向数/n 宏平均 | 双向数/n 合计 | 双向数/original_here |
|---|---|---:|---:|---:|---:|---:|
| guitar_unique | 无（全四曲） | 1262 | +8.81 | 3.39% | 42/1262 = 3.33% | 42/224 = 18.75% |
| guitar_unique | armygeddon | 947 | +9.68 | 4.20% | 39/947 = 4.12% | 39/182 = 21.43% |
| guitar_unique | chaos_god | 946 | +10.74 | 4.20% | 39/946 = 4.12% | 39/175 = 22.29% |
| guitar_unique | internal_degeneration | 939 | +9.88 | 4.31% | 40/939 = 4.26% | 40/179 = 22.35% |
| guitar_unique | mutilated_mime | 954 | **+4.92** | **0.84%** | **8/954 = 0.84%** | **8/136 = 5.88%** |
| backing_unique | 无（全四曲） | 1263 | -0.30 | 0.40% | 5/1263 = 0.40% | 5/368 = 1.36% |
| backing_unique | armygeddon | 946 | +0.70 | 0.53% | 5/946 = 0.53% | 5/293 = 1.71% |
| backing_unique | chaos_god | 947 | -0.35 | 0.53% | 5/947 = 0.53% | 5/286 = 1.75% |
| backing_unique | internal_degeneration | 940 | -0.45 | 0.22% | 2/940 = 0.21% | 2/253 = 0.79% |
| backing_unique | mutilated_mime | 956 | -1.11 | 0.31% | 3/956 = 0.31% | 3/272 = 1.10% |

**集中风险是主要失败案例。** 剔除 `mutilated_mime` 后，`teacher` 吉他独有组净响应从 8.81 降至 **4.92 个百分点**，双向数/n 从 42/1262 降至 **8/954**，双向数/original_here 从 42/224 降至 **8/136**；全部 42 个双向命中中有 34 个来自该曲。与此同时，`muted_negative` 在剔除该曲后仍保留 **11/954** 个双向命中（1.15%），高于 `teacher` 的 8/954，双向数/original_here 也以 11/101 高于 8/136，说明 `teacher` 的合计双向命中优势并不稳健。伴奏独有组是非目标对照。仅移动吉他时，`teacher` 在伴奏参考的位移窗口中净响应为 −0.30 个百分点，剔除 `armygeddon` 后为 +0.70 个百分点。该指标接近零且方向不稳定。伴奏本身没有移动，因此不能把负值判为跟随失败，也不能据此证明模型能识别吉他。

**`both` 整轨对照。** `source=both` 共 64 行（四曲 × 四模型 × 两组 × 两方向），其 `changed_shifted` 全部等于 `original_here`（64/64）。两轨同时移动只是把原位命中搬到位移窗口，不能说明模型跟随了哪条分轨，因此不计入主表；这也是不能把该对照当作声部选择证据的原因。

## 复算、链接与局限

以下命令使用冻结权重，从原始音频复算到独立临时目录。仅复核汇总时，可跳过音频计算，直接将最后一条命令的输入替换为 `research/data/external_motion.csv`。

```powershell
$env:PYTHONPATH="$env:TEMP\auto-first-time-eval\libs;research"
$env:OPENBLAS_NUM_THREADS='1'
$out = (New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid()))).FullName
py -B research/external_motion.py local/muldjord.tar.gz local/frame-validation/weights.npz local/guitar-teacher/weights.npz "$out/external.csv"
py -B research/motion_summary.py "$out/external.csv" "$out/summary.csv"
```

已从 192 行原始表独立核对 [40 行汇总](data/motion_summary.csv)的分母、计数、宏平均和合并比率。两方向共享同一批参考，双向命中每曲只计一次。

解释边界：共同参考只表示单轨 flux 路径差集代理，邻近命中不代表匹配到具体音符、音高或声部，不能称为吉他识别提升、声部准确率或真人注意力标签。四曲均来自同一位外部作者且已看过，没有跨作者验证，也没有真人听辨；结果不改变冻结权重、默认连续性奖励 0.15 或现行方案。
