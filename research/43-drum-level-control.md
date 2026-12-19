# 43 · 内部整体 RMS 归一化与加入旋律内容的 2×2 对照

[返回首页](../README.md) · [41 配对鼓保留](41-drum-retention.md) · [39 Groove 迁移](39-groove-transfer.md) · [35 固定打分门控](35-side-ablation.md) · [复算脚本](drum_level_control.py) · [专项测试](test_drum_level_control.py) · [主快照](data/drum_level_control.csv) · 本地明细、日志与复算（本地材料）

41 号把 **D**（同一 8 小节鼓层）与 **X = D+T**（叠加同一 7KA 旋律层 T）的检测差异记为配对干预，并在局限中指出 `voice_audio.features` 会先按**每个输入自身的整体 RMS** 归一化。本页只分离这个内部 RMS 分母与旋律内容：固定相同的六段 D/X、六个冻结模型和 544 个鼓参考，构造 2×2 四条件 D/rD、D/rX、X/rD、X/rX。**不训练、不调参、不选阈值、不校时、不改默认、不另下混；仅使用原立体声条件（两段单声道源按 06 规则广播）**。这是需要已知 D/T 分轨的反事实特征诊断，不是感知掩蔽、真人注意力或部署结论，也不是独立验证（六段和 7KA 旋律层均已在 06/39/41 使用）。

## 1. 设计、输入与固定口径

- **输入与核验**：复用 `drum_retention.collect_inputs` 的六段 `D` 与 `X=D+T`，并逐项验证 `X` 等于 06 叠加层（6/6 段 PCM 哈希 `x_equals_41_overlay=1`）、参考共 544 个（kick 141、snare 177、oh 13、ch 213）。41 号主快照及 `inputs/predictions/matched_events/reference_events` 本地明细按哈希核验后使用；六个模型文件推理前后重新核验字节未变（`raw/models.csv`）。源包、Groove 和 41 历史基线均按 41 号流程核验，环境与日志只写入本机 `local/drum-level-43/`。
- **新脚本内复刻特征**：重采样至 16 kHz 得到 `d16`、`x16` 后，计算
  `rD = max(sqrt(mean(d16**2)), 1e-7)`，`rX = max(sqrt(mean(x16**2)), 1e-7)`；
  四条件为 `D/rD = d16/rD`、`D/rX = d16/rX`、`X/rD = x16/rD`、`X/rX = x16/rX`。随后复刻原 Mid/Side、40 ms Hann 窗（10 ms 步长）、56 频带对数窗与 6 个时刻拼接。**唯一变量是进入 FFT 前所除的全局 RMS**；复用原 `1e-7` 下限，不是对 PCM 预乘增益。
- **特征两端与门控核验**：`D/rD`、`X/rX` 的自归一特征与 `voice_audio.features(D,X)` **12/12 逐元素完全相等**（`np.array_equal`，六段×两端）；两条交叉归一化在所有段均确实改变特征（`D/rD` 对 `D/rX` 差异元素 459,760–919,520，`X/rX` 对 `X/rD` 均为 919,520；`rX/rD` 为 1.353–1.439）。打分、阈值、峰值参数、可选 hat 门控和非空帧门控沿用 35 号固定实现（六模型均无 `hat_bank`，144/144 门控计数闭合），端点直接对比 `voice_audio.predict` 为 72/72 一致。
- **41 复原**：四条件仍用 `drum_retention.match_indices` 的 ±25 ms 含端点有序贪心一对一匹配。`D/rD` 复现 41 的 `D`、`X/rX` 复现 41 的 `D+T`：逐预测 **72/72**、命中索引 **72/72**、41 `lost` 参考集合 **72/72** 与全 210 个 model×段/族+合计 `all` 层的 TP/FP/FN/P/R/F1/四格/保留率逐项一致（`raw/endpoint_restore.csv`、`raw/reference_events.csv`）。
- **指标与空分母**：TP/FP/FN 按条件统计，`predicted=TP+FP`；P/R/F1 在分母为 0 时留空并保留空串；**相对 D/rD 保留** = 同时被当前条件与 D/rD 命中的参考数 ÷ 当前组 D/rD 的 TP，分母为 0 时留空并记 `retention_empty=1`。`X/rX` 的该保留率与 41 号 `retention_rate` 在 210 行逐行一致。每个参考的四条件命中位按条件顺序 `(D/rD, D/rX, X/rD, X/rX)` 写成 4 位 `pattern16`；`raw/pattern_counts.csv` 每组 16 模式之和等于参考数，`raw/lost_cells.csv` 的 41 `lost` 子集四格之和等于该组 `lost41`。
- **数据规模**：主快照 `data/drum_level_control.csv` 共 **840** 行 = 6 模型 ×（6 段 + TOTAL）×（4 鼓族 + drums4 微平均）× 4 条件，每行含 reference、predicted、TP、FP、FN、P、R、F1、lost41、相对 D/rD 保留与空分母标记；逐段、逐族与合计明细均在其中。各层逐段/逐族加总闭合，包含 36 个零参考组与保留率空分母组。

## 2. 结果：四条件 drums4 微平均（TOTAL，all，±25 ms；数值四舍五入到 6 位，全精度见主快照）

| 模型 | 条件 | TP/FP/FN | P | R | F1 | 相对 D/rD 保留 |
|---|---|---:|---:|---:|---:|---:|
| `orig` | `D/rD` | 221/142/323 | 0.608815 | 0.406250 | 0.487321 | 1.000000 |
| `orig` | `D/rX` | 193/123/351 | 0.610759 | 0.354779 | 0.448837 | 0.873303 |
| `orig` | `X/rD` | 49/200/495 | 0.196787 | 0.090074 | 0.123581 | 0.158371 |
| `orig` | `X/rX` | 44/156/500 | 0.220000 | 0.080882 | 0.118280 | 0.144796 |
| `mono36` | `D/rD` | 197/180/347 | 0.522546 | 0.362132 | 0.427796 | 1.000000 |
| `mono36` | `D/rX` | 189/162/355 | 0.538462 | 0.347426 | 0.422346 | 0.954315 |
| `mono36` | `X/rD` | 26/99/518 | 0.208000 | 0.047794 | 0.077728 | 0.096447 |
| `mono36` | `X/rX` | 24/84/520 | 0.222222 | 0.044118 | 0.073620 | 0.086294 |
| `joint36` | `D/rD` | 202/175/342 | 0.535809 | 0.371324 | 0.438654 | 1.000000 |
| `joint36` | `D/rX` | 192/152/352 | 0.558140 | 0.352941 | 0.432432 | 0.945545 |
| `joint36` | `X/rD` | 43/234/501 | 0.155235 | 0.079044 | 0.104750 | 0.153465 |
| `joint36` | `X/rX` | 39/195/505 | 0.166667 | 0.071691 | 0.100257 | 0.138614 |
| `multi38` | `D/rD` | 184/111/360 | 0.623729 | 0.338235 | 0.438617 | 1.000000 |
| `multi38` | `D/rX` | 172/94/372 | 0.646617 | 0.316176 | 0.424691 | 0.929348 |
| `multi38` | `X/rD` | 39/137/505 | 0.221591 | 0.071691 | 0.108333 | 0.163043 |
| `multi38` | `X/rX` | 33/112/511 | 0.227586 | 0.060662 | 0.095791 | 0.135870 |
| `joint06` | `D/rD` | 338/54/206 | 0.862245 | 0.621324 | 0.722222 | 1.000000 |
| `joint06` | `D/rX` | 327/46/217 | 0.876676 | 0.601103 | 0.713195 | 0.967456 |
| `joint06` | `X/rD` | 234/253/310 | 0.480493 | 0.430147 | 0.453928 | 0.659763 |
| `joint06` | `X/rX` | 226/202/318 | 0.528037 | 0.415441 | 0.465021 | 0.642012 |
| `mixed06` | `D/rD` | 337/45/207 | 0.882199 | 0.619485 | 0.727862 | 1.000000 |
| `mixed06` | `D/rX` | 329/31/215 | 0.913889 | 0.604779 | 0.727876 | 0.976261 |
| `mixed06` | `X/rD` | 236/60/308 | 0.797297 | 0.433824 | 0.561905 | 0.694362 |
| `mixed06` | `X/rX` | 231/40/313 | 0.852399 | 0.424632 | 0.566871 | 0.685460 |

- 在 `D/rD→D/rX` 的同一 D 内容下只改 RMS 分母：六模型 TP 减少 8–28、FP 减少 8–23，F1 变化分别为 −0.038、−0.005、−0.006、−0.014、−0.009、+0.000；`D/rX` 不含旋律 T，不能把它当作可在叠加混音上使用的检测器。
- 在 `X/rX→X/rD` 的同一 X 内容下只改 RMS 分母：所有模型 TP 增加（+2 到 +8），但 FP 增幅更大（+15 到 +51），F1 仅小幅变化且 `mixed06` 的 FP 从 40 增至 60。
- **逐族/逐段**完整计数、P/R/F1、TP/FP/FN 与相对 D/rD 保留见[主快照](data/drum_level_control.csv)；例如 `mixed06` 各族 TOTAL 的详细表见下节镲片反例与 `raw/recovery_costs.csv`。

## 3. 41 `lost` 子集：四格、16 模式、次序依赖与交互

41 的 `lost` 定义为 `D/rD` 命中且 `X/rX` 未命中（每个 model×段×族逐参考复原）。对 `lost` 参考只看两个中间条件 `D/rX`、`X/rD`：固定报告四格（两者均中 / 仅D/rX中 / 仅X/rD中 / 均不中），同时给出全部 16 个四条件命中模式。

### 3.1 `lost` 四格与交互（6 模型，TOTAL drums4；完整 210 组见 `raw/lost_cells.csv`）

| 模型 | lost 总数 | 均中 | 仅 D/rX | 仅 X/rD | 均不中 | 恢复损失（D/rX / X/rD / 任一） | 交互 I：+1 / 0 / −1 |
|---|---:|---:|---:|---:|---:|---|---|
| `orig` | 189 | 3 | 158 | 0 | 28 | 161 / 3 / 161 | 28 / 158 / 3 |
| `mono36` | 180 | 2 | 169 | 0 | 9 | 171 / 2 / 171 | 9 / 169 / 2 |
| `joint36` | 174 | 3 | 160 | 0 | 11 | 163 / 3 / 163 | 11 / 160 / 3 |
| `multi38` | 159 | 5 | 141 | 0 | 13 | 146 / 5 / 146 | 13 / 141 / 5 |
| `joint06` | 121 | 6 | 106 | 0 | 9 | 112 / 6 / 112 | 9 / 106 / 6 |
| `mixed06` | 106 | 3 | 95 | 0 | 8 | 98 / 3 / 98 | 8 / 95 / 3 |

- 四格之和逐组等于该组 `lost41`，`lost41` 逐 model×段×族与 41 号快照及参考索引集合逐项一致（210 组，`raw/lost_cells.csv` 与 `raw/reference_events.csv`）。
- 交互定义（参考级命中指示 `Y`，1=命中）：`I = Y(X/rX) − Y(X/rD) − Y(D/rX) + Y(D/rD)`。在 41 `lost` 子集上 `Y(D/rD)=1、Y(X/rX)=0`，所以 `I = 1 − hit(D/rX) − hit(X/rD)`：均中为 −1、仅一个中间条件中为 0、均不中为 +1。六模型均同时存在“均中”“仅 D/rX”“均不中”，而“仅 X/rD”在六模型所有段/族均为 **0**；这不是对称的单一路径。
- **次序依赖**：以 `mixed06` drums4 为例，沿“先归一化”路径 `D/rD(106) → D/rX(98) → X/rX(0)`，第一步保留 98 个 `lost`，第二步全丢；沿“先加旋律”路径 `D/rD(106) → X/rD(3) → X/rX(0)`，第一步只剩 3 个，第二步全丢。两条路径的中间态不同，且均中 3、均不中 8 产生非零交互；不能把 41 的丢失单独归因于“旋律内容”或“RMS 归一化”，也不能用单一路径代替 2×2 四格。

### 3.2 16 个四条件命中 bit pattern（TOTAL drums4；位序 D/rD, D/rX, X/rD, X/rX；完整 3360 行见 `raw/pattern_counts.csv`）

| pattern16 | orig | mono36 | joint36 | multi38 | joint06 | mixed06 |
|---|---:|---:|---:|---:|---:|---:|
| `0000` | 309 | 339 | 329 | 350 | 195 | 205 |
| `0001` | 0 | 0 | 0 | 0 | 0 | 0 |
| `0010` | 2 | 0 | 1 | 1 | 2 | 2 |
| `0011` | 12 | 7 | 11 | 8 | 9 | 0 |
| `0100` | 0 | 1 | 1 | 1 | 0 | 0 |
| `0101` | 0 | 0 | 0 | 0 | 0 | 0 |
| `0110` | 0 | 0 | 0 | 0 | 0 | 0 |
| `0111` | 0 | 0 | 0 | 0 | 0 | 0 |
| `1000` | 28 | 9 | 11 | 13 | 9 | 8 |
| `1001` | 0 | 0 | 0 | 0 | 0 | 0 |
| `1010` | 0 | 0 | 0 | 0 | 0 | 0 |
| `1011` | 0 | 0 | 0 | 0 | 2 | 0 |
| `1100` | 158 | 169 | 160 | 141 | 106 | 95 |
| `1101` | 0 | 0 | 0 | 0 | 0 | 0 |
| `1110` | 3 | 2 | 3 | 5 | 6 | 3 |
| `1111` | 32 | 17 | 28 | 25 | 215 | 231 |

- 每个模型 16 模式之和均为 544；逐段/逐族/微平均组均逐项闭合。`1010`（仅 X/rD 命中）在所有模型为 0；`1110`（均中）和 `1000`（均不中）说明两端端点之间的差异不能由单个中间条件线性相加解释。

### 3.3 恢复命中伴随的误报代价（TOTAL drums4；FP 与相对端点差值）

| 模型 | lost | D/rX 恢复 lost | FP：D/rD→D/rX（ΔD/rD, ΔX/rX） | X/rD 恢复 lost | FP：X/rX→X/rD（ΔX/rX, ΔD/rD） |
|---|---:|---:|---|---:|---|
| `orig` | 189 | 161 | 142→123（−19, −33） | 3 | 156→200（+44, +58） |
| `mono36` | 180 | 171 | 180→162（−18, +78） | 2 | 84→99（+15, −81） |
| `joint36` | 174 | 163 | 175→152（−23, −43） | 3 | 195→234（+39, +59） |
| `multi38` | 159 | 146 | 111→94（−17, −18） | 5 | 112→137（+25, +26） |
| `joint06` | 121 | 112 | 54→46（−8, −156） | 6 | 202→253（+51, +199） |
| `mixed06` | 106 | 98 | 45→31（−14, −9） | 3 | 40→60（+20, +15） |

- `X/rD` 相对同内容的 `X/rX` 仅换分母：恢复 2–6 个 `lost` 参考，却额外增加 15–51 个 FP；`orig/joint36/mixed06` 的 F1 分别下降 0.156、0.042、0.005。
- `D/rX` 相对同内容的 `D/rD` 仅换分母：保留 146–171 个 `lost` 命中，但同时将 D 内容的 TP 降到 172–327（见主表），且去掉了旋律 T；因此这些数字只是反事实特征层面的归一化效应，不是可部署的恢复方案。

## 4. `mixed06` 闭镲（ch）与开镲（oh）反例及原始证据

### 4.1 `mixed06` TOTAL 逐族指标（±25 ms；`—` 为 0 分母留空）

| 族 | 条件 | ref | pred | TP | FP | FN | P | R | F1 | 相对 D/rD 保留 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ch` | `D/rD` | 213 | 82 | 80 | 2 | 133 | 0.975610 | 0.375587 | 0.542373 | 1.000000 |
| `ch` | `D/rX` | 213 | 77 | 76 | 1 | 137 | 0.987013 | 0.356808 | 0.524138 | 0.950000 |
| `ch` | `X/rD` | 213 | 62 | 28 | 34 | 185 | 0.451613 | 0.131455 | 0.203636 | 0.350000 |
| `ch` | `X/rX` | 213 | 48 | 26 | 22 | 187 | 0.541667 | 0.122066 | 0.199234 | 0.325000 |
| `oh` | `D/rD` | 13 | 12 | 0 | 12 | 13 | 0.000000 | 0.000000 | 0.000000 | — |
| `oh` | `D/rX` | 13 | 5 | 0 | 5 | 13 | 0.000000 | 0.000000 | 0.000000 | — |
| `oh` | `X/rD` | 13 | 2 | 0 | 2 | 13 | 0.000000 | 0.000000 | 0.000000 | — |
| `oh` | `X/rX` | 13 | 0 | 0 | 0 | 13 | — | 0.000000 | 0.000000 | — |

- `mixed06` 闭镲 `ch`：D/rD 命中 80、`lost=54`、`both=26`、`added=0`、`neither=133`；`lost` 四格为均中 2 / 仅 D/rX 48 / 仅 X/rD 0 / 均不中 4。`D/rX` 恢复 50/54 个 `lost` 但 FP 仅 1（相对 D/rD 2、X/rX 22）；`X/rD` 只恢复 2/54（均为均中格）却伴随 FP 34（相对 X/rX +12、相对 D/rD +32）。逐段看，54 个 lost 主要集中在 `drummer8/eval_session/7`（34）、`drummer5/eval_session/7`（13）、`drummer9/session1/7`（5）、`drummer1/eval_session/1`（2）；`X/rD` 的 34 个 ch FP 有 13 个在参考数为 0 的 `drummer3/session1/11`、11 个在 `drummer9`（参考 23）、5 个在 `drummer5`（参考 65）、其余 5 个在 `drummer1/7/8`。
- `mixed06` 开镲 `oh`：13 个参考（`drummer5` 1 个、`drummer9` 12 个）在四条件下的位模式全为 `0000`，即 **四条件均 0 命中、全部 13 个 FN**；`lost=0`、保留率分母为 0 全程留空。`D/rD` 的 12 个 oh 预测全为误报（其中 11 个在无 oh 参考的 `drummer8`、1 个在无 oh 参考的 `drummer7`）；`D/rX` 剩 5 个 FP（都在 `drummer8`），`X/rD` 剩 2 个 FP（`drummer7` 1、`drummer8` 1），`X/rX` 0 预测；这是漏检未改善而不是检测变好。
- **原始证据位置**（构建目录 `local/drum-level-43/build/raw/`；行号含表头行 1）：
  - 全量参考事件：`reference_events.csv`（本地材料）（3,264 行，544×6；含四条件每位与匹配索引）；`mixed06` 镲片子集：`mixed06_cymbal_events.csv`（本地材料）（226 行）与 `mixed06_cymbal_predictions.csv`（本地材料）（288 行）。
  - 闭镲具体反例（`mixed06_cymbal_events.csv`）：
    - 均中格：第 70 行 `drummer5/eval_session/7` ch `ref_index=5`，参考 858.696425 ms，最近旋律 1.553568 ms，`pattern16=1110`；D/rD 预测 860 ms/score 0.279069，D/rX 860/0.265273，X/rD 860/0.174634，X/rX 未命中（对应预测行见 `mixed06_cymbal_predictions.csv` 第 36、67、97 行）。
    - 仅 D/rX 格：第 54 行 `drummer1/eval_session/1` ch `ref_index=52`，参考 11730.083021 ms，最近旋律 51.511592 ms，`pattern16=1100`；D/rD 预测 11750/0.176632，D/rX 11750/0.171591，X/rD、X/rX 未命中。
    - 均不中格：第 34 行 `drummer1/eval_session/1` ch `ref_index=32`，参考 7339.680519 ms，最近旋律 53.966233 ms，`pattern16=1000`；仅 D/rD 预测 7360/0.171478。
    - 仅 X/rD 格：六模型 TOTAL 及所有段/族均为 0，无此类参考。
  - 开镲具体反例（`mixed06_cymbal_events.csv`）：第 64 行 `drummer5/eval_session/7` oh `ref_index=0`，参考 2607.792202 ms（最近旋律 36.363631 ms），`pattern16=0000`；第 194 行 `drummer9/session1/7` oh `ref_index=1`，参考 622.5 ms（最近旋律 20.357143 ms），同样 `pattern16=0000`。无 oh 参考段的 FP 例子见 `mixed06_cymbal_predictions.csv` 第 140、142 行（`drummer7/eval_session/1` oh，D/rD 与 X/rD 均在 10 ms/score 0.220239）及第 197 行（`drummer8/eval_session/7` oh，D/rX 830 ms/0.249375）。

## 5. 复算、测试、日志与产物

在项目根目录 PowerShell（先确认 `$d = Join-Path $env:TEMP 'auto-first-time-eval'` 下 `source.zip`、`groove`、`libs` 存在）：

```powershell
$d = Join-Path $env:TEMP 'auto-first-time-eval'
$env:PYTHONPATH = "$d\libs;research"

py -B research/drum_level_control.py --root "$d\groove" --archive "$d\source.zip" --out local/drum-level-43/build --snapshot research/data/drum_level_control.csv
py -B research/drum_level_control.py --root "$d\groove" --archive "$d\source.zip" --out local/drum-level-43/recompute-1
py -B research/drum_level_control.py --root "$d\groove" --archive "$d\source.zip" --out local/drum-level-43/recompute-2
py -B -m unittest discover -s research -p test_drum_level_control.py -v
py -B -m unittest discover -s research
py -B research/reproduce.py
```

- **主快照**：[`research/data/drum_level_control.csv`](data/drum_level_control.csv)，840 数据行，104,042 字节，SHA-256 `8912696b0123ab4f10d98d4f673e9f59a210ec2adb069e70a7d02c503b5ffc06`；与 `local/drum-level-43/build/`、`recompute-1/`、`recompute-2/` 三份输出逐字节一致（`logs/recompute-compare.log`（本地材料） `RESULT=IDENTICAL`）。
- **本地明细**（`build/raw/` 13 个 CSV；`recompute-1/raw/`、`recompute-2/raw/` 逐字节一致）：`conditions.csv` 4 行、`models.csv` 6 行、`inputs.csv` 6 行、`endpoint_restore.csv` 72 行、`gates.csv` 144 行、`predictions.csv` 7192 行、`matched_events.csv` 4105 行、`reference_events.csv` 3264 行、`pattern_counts.csv` 3360 行、`lost_cells.csv` 840 行、`recovery_costs.csv` 210 行、`mixed06_cymbal_events.csv` 226 行、`mixed06_cymbal_predictions.csv` 288 行。完整 SHA-256 与冻结源核验见比对日志。
- **实际退出码均为 0**：构建 build.log（本地材料）（31.827 s；`snapshot_rows=840 models=6 inputs=6 conditions=4 patterns=3360 lost_cells=840 self_exact=12/12 cross_changed=12/12 endpoint_restore=72 ... 72/72`）；两次新路径复算 recompute-1.log（本地材料）（34.056 s）、recompute-2.log（本地材料）（27.458 s）；字节/哈希比对 recompute-compare.log（本地材料） `RESULT=IDENTICAL`；专项 12 项 20.625 s targeted-tests.log（本地材料）；全量 **363 项通过**、303.867 s full-unittest.log（本地材料）；`reproduce.py` 输出 `OK - community, sections, pairs, corpus`（0.335 s）reproduce.log（本地材料）。
- **专项覆盖**：两端自归一特征与 `voice_audio.features` 精确数组相等（合成 + 六段实时复算）、1e-7 下限与拒绝低于下限、交叉归一化确实改变特征、16 模式/四格/210 组参考闭合、空分母与篡改拒绝、41 逐预测/命中索引/`lost` 集合复原、35 固定门控闭合、`mixed06` 闭镲/开镲反例与原始行核对、已有/受保护路径与 CLI 防覆盖。

## 6. 局限与风险

- **仅诊断，不是感知或部署结论**：`D/rX`、`X/rD` 依赖已知分轨 D 和 T，混音端通常无法提供这种反事实输入；结果只说明固定检测器特征与打分对内部整体 RMS 分母和旋律内容的敏感性，不是“旋律掩蔽”、注意力规律、真人听感或可玩性结论。
- **内部 RMS 非线性**：分母改变不仅改变绝对电平，还经 `log1p` 频带和非线性峰值门控改变分数；且 `D/rX` 同时缺少 T 内容，`X/rD` 改变了 X 的整体尺度。交互和次序依赖已按四格与 16 模式报告，不能按单一路径归因。
- **重复探索与非独立验证**：六段、7KA 旋律层和六个模型均已在 06/39/41 使用，没有新曲、新鼓手或真人标注；没有显著性检验或置信区间。`mixed06` 开镲 0 命中、单位置误报变化只是该批六段上的描述性复测，不能外推为开镲检测改进。
- **范围与产物**：未训练、未改阈值/默认/旧代码、未校时、未下混、未联网、未提交、未外传。原始曲包、Groove 与第三方模型仅本地使用；本次仅新增 `research/drum_level_control.py`、`research/test_drum_level_control.py`、`research/43-drum-level-control.md`、`research/data/drum_level_control.csv` 与 `local/drum-level-43/` 内明细/日志/复算，并在 README 原字节末尾追加 43 链接。
