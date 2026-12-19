# 34 · 立体声混音中七类检测器的被选/背景覆盖与单边偏向

[返回首页](../README.md) · [29 同刻分歧](29-choice-conflicts.md) · 33 本地审计（本地材料） · [05 声部检测](05-voices.md) · [复算脚本](mix_choice_coverage.py)

本页回到真实立体声混音，检验固定的七类声部起音检测器（[voice_audio.py](voice_audio.py) + 本机 voices.npz（本地材料））能否在同一个精确时刻同时给出**被谱面选择的声部**与**纯背景声部**候选，以及只检测到其中一方时偏向哪一方。三组各只渲染一次 96 秒，分别输入原立体声和左右均值复制双声道；不训练、不调阈值、不选择最优配置。所有结论都是同曲、已见音色下的事后开发诊断，不是泛化成绩、声部真值或真人注意力证据。

## 1. 输入、PCM 哈希与固定检测器

- **原包**：`TEMP/auto-first-time-eval/source.zip`，1,431,706 字节，SHA-256 `1c7fe9af27b4c3e1fb9d7aa8b8a10f6e8b975b6103210b0dad8662ba2b4c8349`，与 [reproduce.py](reproduce.py) 的 `ARCHIVE_SHA256` 及 29 号基线一致。
- **固定模型**：`local/voices.npz`，44,506 字节，SHA-256 `4ea3b7dae1b32e1ae1a974576d4c954f58089becd59a88010a778fb21a847ace`；类别顺序核验为 `('bass', 'piano', 'lead', 'kick', 'snare', 'oh', 'ch')`。脚本只读调用 `voice_audio.predict`，没有任何训练或权重/阈值改动。
- **分组与精确时刻**：完全沿用 [29 号](29-choice-conflicts.md) 的 `choice_conflicts.load_charts` / `group_charts` 精确 `(measure, Fraction)` 时刻与 full 窗口 `#001–056`（96 秒 = 4,233,600 帧；渲染到绝对帧 57×BAR=4,309,200 后切 `[BAR, 57×BAR)`，尾音在窗口右端截断）。G6/G2 内各谱 full 全事件文件名多重集（含 BGM）逐项核验一致；G1 只有单谱 14KA。
- **PCM 哈希**：每组只用代表谱渲染一次（G6→5KN、G2→5KA、G1→14KA），取小端 float64 字节 SHA-256；三组均逐字等于 29 号冻结值（pcm_hashes.csv（本地材料））：

| 组 | 谱数 | 谱面 | full 唯一全事件时刻 | full 事件数 | PCM SHA-256（=29 号） | 与 29 一致 |
|---|---:|---|---:|---:|---|---|
| G6 | 6 | 5KN, 5KH, 7KN, 7KH, 14KN, 14KH | 657 | 1,494 | `3b323b33bd96af03675d9da735c3b3ab6b4efe20e00174d37aef20d3646a9d99` | 是 |
| G2 | 2 | 5KA, 7KA | 797 | 1,821 | `f4327f81095c32beaabb6d22e58ab85315473ac3a4b0677eb02dbc68674422d1` | 是 |
| G1 | 1 | 14KA | 797 | 1,820 | `3bbbf5d0cd7d6e014866d456e072f51928f649b179cc75a10c156e88b3b6e027` | 是 |

- **两个输入**：`stereo` 为上述原立体声 float64 窗口；`mono` 为逐帧 `(L+R)/2` 复制到左右两个完全相同声道的双声道数组（`mono_downmix`，[mix_choice_coverage.py](mix_choice_coverage.py)）。两种输入使用完全相同的参考起音列表与同一模型。

## 2. 统计口径

### 2.1 时刻族对、逐谱方向票与三类方向

- 对每组在**每个 full 全事件时刻**（不分可玩/背景，含 BGM 事件）取全部该时刻样本文件名；用 `voice_study.family(filename)` 映射，仅当结果属于 `NAMES` 七类时视为**可识别族**。未知族（`clap`、`cym`、`hoo`、`scratch`、`other` 等）不进入族对端点，另在 §3.3 报告排除统计。
- 同一时刻同族多个样本（重复采样）**合并为一个族**：只按“该族是否存在、是否有至少一个可玩样本”判定，既不重复产生族对，也不按样本数增加票数。不同族两两组成无序对（按 `NAMES` 顺序规范为 `family_a`、`family_b`）。
- **逐谱方向票**：对某时刻族对 `{a,b}` 和某谱，仅当“一族有至少一个可玩样本（`p=1`），另一族全部样本都是纯背景（`p=0`）”时投给有可玩样本的族；两族均可玩、两族都纯背景或跨谱方向相反时按规则不投/形成相反票。重复样本不改变族级标志。
- **组内方向分类**：把组内各谱的方向票汇总（未投票的谱不计数）：
  - `consistent`（一致）：至少 1 张方向票且全部指向同一族；记录 `selected_family` 为该方向族，另一族为背景族；
  - `conflict`（冲突）：同时出现指向两族的票（相反票）；
  - `no_vote`（无票）：没有任何方向票（含双选无票与全背景）。
- **唯一计数单位**：`(group_id, measure, exact Fraction, unordered family pair)` 只计一次；逐谱方向完整保留在 pair_votes.csv（本地材料）（10,797 行）和 `pairs.csv` 的 `chart_directions` 字段。
- **G1 注意**：G1 只有 14KA 一谱，其单票必然只能落入“一致/无票”，不可能出现冲突；这里的“一致”是单谱票的字面分类，不是跨谱共识。因此多谱投票结论以 `G6+G2` 汇总为准，G1 单列用于覆盖与单谱核查，`ALL` 为三组渲染结果之和。

### 2.2 全时间线分族匹配与覆盖读取

- **按族**（7 类）在每组、每个输入上独立匹配，**先匹配、后取族对**，绝不按方向筛选起音后再匹配。
- **参考起音**：该组代表谱 full 时间线（#001–056，96 秒）全部真实该族起音，**包含可玩与纯背景**；同族同精确时刻的重复样本合并为一个起音（本数据中实际无重复，合并口径仍实现并测试）。G6/G2/G1 分别匹配，若两组同谱声部相同也不跨组复用匹配结果。
- **预测**：`voice_audio.predict` 在该输入整段 96 秒上的全部该族检出时刻（毫秒）。
- **一对一匹配**：仅允许 `|pred - ref| ≤ 25 ms`（含边界），一个起音最多配一个预测、一个预测最多配一个起音。目标次序为：**先最大化匹配数，再最小化绝对偏差总和**；并列时使用确定性字典序规则：按参考起音时间升序优先匹配更早的参考，再优先更早的预测时间（未匹配排在已匹配之后），输出唯一确定。判定与代价用精确整数单位 `1/441 ms`（`pred_ms×441` 对 `frame_offset×10`，阈值 `25×441=11,025`），避免浮点边界误差。
- **覆盖类别**：对某唯一族对和某输入，读取该精确时刻两族起音是否在上述全局匹配中被命中：
  - `both`：两族都被检出；`only_one`：仅一族被检出；`none`：两族均未检出。
  - 对 `consistent` 族对，进一步把 `only_one` 细分为 `only_selected`（仅命中方向票选中的族）与 `only_background`（仅命中纯背景族）；`conflict`/`no_vote` 没有唯一的选中/背景方向，不细分（相应字段留空）。
- **主表结构**：[mix_choice_coverage.csv](data/mix_choice_coverage.csv) 为 40 行长表 = 5 个 scope（G6、G2、G1、`G6+G2`、`ALL`）× 2 个输入（`stereo`、`mono`）× 4 个 vote_class（`all`、`consistent`、`conflict`、`no_vote`）。每行给出 `pairs` 分母及 `both_detected / only_one / only_one_selected / only_one_background / none_detected` 与对应比例；非 `consistent` 行的细分字段留空。

## 3. 结果

### 3.1 分组与汇总覆盖

**表 3.1 全部唯一族对（`vote_class=all`）的覆盖；各组和汇总两输入**

| scope | 输入 | 唯一族对 | 两者检出 | 仅一检出 | 均无检出 |
|---|---|---:|---:|---:|---:|
| G6 | stereo | 1,114 | 819 (73.52%) | 258 (23.16%) | 37 (3.32%) |
| G6 | mono | 1,114 | 143 (12.84%) | 564 (50.63%) | 407 (36.54%) |
| G2 | stereo | 1,372 | 925 (67.42%) | 394 (28.72%) | 53 (3.86%) |
| G2 | mono | 1,372 | 153 (11.15%) | 651 (47.45%) | 568 (41.40%) |
| G1 | stereo | 1,369 | 925 (67.57%) | 391 (28.56%) | 53 (3.87%) |
| G1 | mono | 1,369 | 153 (11.18%) | 651 (47.55%) | 565 (41.27%) |
| G6+G2 | stereo | 2,486 | 1,744 (70.15%) | 652 (26.23%) | 90 (3.62%) |
| G6+G2 | mono | 2,486 | 296 (11.91%) | 1,215 (48.87%) | 975 (39.22%) |
| ALL | stereo | 3,855 | 2,669 (69.23%) | 1,043 (27.06%) | 143 (3.71%) |
| ALL | mono | 3,855 | 449 (11.65%) | 1,866 (48.40%) | 1,540 (39.95%) |

**表 3.2 方向票分类的分母（两输入相同，与检测器无关）**

| scope | 唯一族对 | consistent | conflict | no_vote |
|---|---:|---:|---:|---:|
| G6 | 1,114 | 819 | 53 | 242 |
| G2 | 1,372 | 1,074 | 0 | 298 |
| G1 | 1,369 | 925 | 0 | 444 |
| G6+G2 | 2,486 | 1,893 | 53 | 540 |
| ALL | 3,855 | 2,818 | 53 | 984 |

**表 3.3 一致组（`consistent`）细分：仅一检出拆为仅选中/仅背景**

| scope | 输入 | 一致族对 | 两者检出 | 仅一检出 | 仅选中 | 仅背景 | 均无 |
|---|---|---:|---:|---:|---:|---:|---:|
| G6 | stereo | 819 | 586 | 204 | 143 | 61 | 29 |
| G6 | mono | 819 | 115 | 458 | 454 | 4 | 246 |
| G2 | stereo | 1,074 | 675 | 350 | 307 | 43 | 49 |
| G2 | mono | 1,074 | 93 | 521 | 499 | 22 | 460 |
| G1 | stereo | 925 | 547 | 331 | 297 | 34 | 47 |
| G1 | mono | 925 | 45 | 468 | 464 | 4 | 412 |
| G6+G2 | stereo | 1,893 | 1,261 | 554 | 450 | 104 | 78 |
| G6+G2 | mono | 1,893 | 208 | 979 | 953 | 26 | 706 |
| ALL | stereo | 2,818 | 1,808 | 885 | 747 | 138 | 125 |
| ALL | mono | 2,818 | 253 | 1,447 | 1,417 | 30 | 1,118 |

其余 `conflict` 与 `no_vote` 的两输入三类别完整计数在主表 [mix_choice_coverage.csv](data/mix_choice_coverage.csv) 的对应行；全部行满足 `both + only_one + none = pairs`、`all = consistent + conflict + no_vote`、一致行 `only_one = only_selected + only_background`、`G6+G2 = G6 + G2`、`ALL = G6+G2 + G1`（解析分数下逐项闭合，见 §4 测试与 `check()`）。

要点：

- **原立体声能同时提供两方候选，但并非总是**：`G6+G2` 全部族对中 70.15% 两族均检出，仅 3.62% 两族均无；在一致族对中 66.61% 两者检出、4.12% 均无、29.27% 仅一方检出。也就是说，在多数（约三分之二）一致族对时刻，固定七类检测器在同一混音上同时独立命中了被选族和纯背景族，说明它不只会返回一个“最强声部”。
- **只检测到一方时偏向被选方**：`G6+G2` 一致组 stereo 的 554 个仅一检出中，仅选中 450（81.23%）远多于仅背景 104（18.77%）；G6 为 143 对 61，G2 为 307 对 43，方向一致但强度有差异。这里的“偏向”只是检测覆盖的相对频率，不是检测器输出概率或选择倾向。
- **单声道下混严重破坏覆盖，并制造更强但不可信的“选中偏向”**：`G6+G2` mono 两者检出降至 11.91%（296/2,486），均无升至 39.22%（975/2,486）；一致组仅选中 953 对仅背景 26（97.34% 的仅一票都是仅选中）。这主要来自单声道下混导致 `ch`、`lead`、`oh`、`bass` 等声部大量消失（§3.2），而不是检测器更懂得“选中”；例如 G2 一致组另有 16 对由 stereo `both` 变为 mono `only_background`（仅背景），说明单声道也会偏向背景或在掉选中后留下背景。
- **冲突与无票不能由检测覆盖消解**：G6 有 53 个冲突族对（G2/G1 无冲突），stereo 在 51 个冲突对中两方都检出、2 个仅一、0 个均无；但谱面方向本身 3:2 或 4:2 分裂，检测器同时给出双方并不能决定采音。无票组数量也很大（G6+G2 540 对），其覆盖另列于主表。

### 3.2 分族匹配：立体声与单声道的声部差异

表 3.4 为每组、每输入、每族的 `matched / reference_onsets`（括号内为 predictions 数）；参考为该组 96 秒全时间线全部真实起音（可玩 + 背景），匹配为上述全局一对一最优化结果。完整 42 行与偏差见 family_matching.csv（本地材料），逐起音命中与可玩标志见 matched_onsets.csv（本地材料）（8,986 行），全部预测（含未匹配）见 predictions.csv（本地材料）（7,132 行）。

| 组·输入 | bass | piano | lead | kick | snare | oh | ch |
|---|---|---|---|---|---|---|---|
| G6 stereo | 71/88 (85) | 125/168 (284) | 190/192 (203) | 144/144 (154) | 64/64 (109) | 159/160 (204) | 358/512 (442) |
| G6 mono | 27/88 (27) | 132/168 (404) | 5/192 (5) | 144/144 (266) | 64/64 (193) | 30/160 (30) | 0/512 (0) |
| G2 stereo | 74/87 (81) | 192/237 (249) | 376/384 (383) | 142/143 (151) | 65/65 (106) | 154/159 (179) | 268/508 (352) |
| G2 mono | 24/87 (24) | 183/237 (400) | 1/384 (1) | 143/143 (242) | 65/65 (175) | 20/159 (20) | 0/508 (0) |
| G1 stereo | 74/87 (81) | 191/236 (248) | 376/384 (383) | 142/143 (151) | 65/65 (106) | 154/159 (179) | 269/508 (353) |
| G1 mono | 24/87 (24) | 183/236 (400) | 1/384 (1) | 143/143 (242) | 65/65 (175) | 20/159 (20) | 0/508 (0) |

- 两输入参考起音集合完全相同：每组每族 `reference_onsets`、`reference_playable_onsets`、`reference_background_onsets` 在 stereo 与 mono 逐项一致，总计 4,493 个唯一参考起音（G6 1,328 + G2 1,583 + G1 1,582）。
- 两输入合计 matched 分别为 stereo 3,653 / 4,493（81.30%）与 mono 1,274 / 4,493（28.36%）；匹配代价（总绝对偏差，单位 1/441 ms）分别为 4,479,300 与 1,651,860。立体声中可玩参考命中 1,866/1,992、背景参考命中 1,787/2,501；单声道中分别仅 850/1,992 与 424/2,501。背景起音明确参与匹配并大量命中，未被排除。
- 分族差异比总体更大：stereo 的 `kick`、`snare`、`lead`、`oh` 接近满分召回，但 `ch` 仅 358/512（G6）与 268/508（G2），`piano` 125/168（G6）也不高；mono 下 `ch` 全部消失、`lead` 只剩 5/192（G6）和 1/384（G2）、`oh` 降至 30/160 与 20/159、`bass` 降至 27/88 与 24/87，而 `kick`、`snare` 仍为 100%、`piano` 约 77–78%。因此 stereo 的“两者检出”与 mono 的“仅选中”强烈依赖具体族，不能解读为跨类一致的知觉或选择能力；也不比较各族未校准分数。

### 3.3 未知族排除统计

`voice_study.family` 输出不在 `NAMES` 七类内的族全部排除出族对端点；注意它们**并未从音频或检测输入中移除**，仍是混音与模型输入的一部分。逐组统计见 unknown_summary.csv（本地材料），逐未知族见 unknown_families.csv（本地材料）：

| 组 | 全事件数 | 可识别事件 | 未知族事件 | 未知事件率 | 含未知族时刻 | 保留可识别族对 | 排除候选族对 | 全部族名候选对 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G6 | 1,494 | 1,328 | 166 | 11.11% | 142/657 | 1,114 | 399 | 1,513 |
| G2 | 1,821 | 1,583 | 238 | 13.07% | 215/797 | 1,372 | 497 | 1,869 |
| G1 | 1,820 | 1,582 | 238 | 13.08% | 215/797 | 1,369 | 497 | 1,866 |

未知族事件按族名：G6 为 `clap:64, cym:4, hoo:12, other:66, scratch:20`；G2 与 G1 均为 `clap:83, cym:4, hoo:16, other:64, scratch:71`。其中 `other` 是 `voice_study.family` 对非 `b_` 前缀文件的桶（混合 amen/fx/loop/rev_cym/vocal 等多个文件名，同一时刻可能出现多个），因此“未知族名候选对”把每个未知族名各当作一个类别，`排除候选族对 = 全部族名候选对 − 保留可识别族对`（含未知–未知与未知–可识别对）。未知族也解释了为什么保留族对并非全部事件时刻的笛卡尔积。

### 3.4 #013+3/8 G6 lead/oh 具体例

数据行见 examples.csv（本地材料） 第 2 行（含表头物理行号）及 example_013_predictions.csv（本地材料）；逐谱方向见 pair_votes.csv（本地材料） 对应行（也可在 pairs.csv（本地材料） 按 `group_id=G6, measure=13, fraction=3/8, family_a=lead, family_b=oh` 查找）。

- 精确时刻 `#013+3/8`，帧偏移 935,550，时间 21,214.285714 ms；该时刻可识别族为 `lead`、`oh`、`ch`，其中 `lead/oh` 族对在一次组时刻中只计一次。
- 逐谱方向：5KN→`oh`（oh 可玩、lead 背景）、5KH→`oh`、7KN→`lead`（lead 可玩、oh 背景）、7KH→`none`（两族均可玩，双选无票）、14KN→`lead`、14KH→`lead`。方向票 **oh 2 : lead 3** 相反，分类 `conflict`，没有唯一 `selected_family`。
- 原立体声：`lead` 与 `oh` 都命中 → `stereo_coverage=both`。附近预测（±100 ms，仅按原始输出列出，不跨族比较分数）：

| 输入 | 预测时间 ms | 族 | 原始 score | 相对目标时刻 ms | 是否匹配目标参考 |
|---|---:|---|---:|---:|---|
| stereo | 21,210 | oh | 0.414025 | -4.285714 | 是（帧 935,550） |
| stereo | 21,220 | lead | 0.373545 | +5.714286 | 是（帧 935,550） |
| stereo | 21,220 | ch | 0.174716 | +5.714286 | 是（帧 935,550） |
| stereo | 21,220 | piano | 0.153499 | +5.714286 | 否 |
| mono | 21,220 | piano | 0.244426 | +5.714286 | 否 |

- 左右均值复制双声道（mono）：`lead` 与 `oh` 在该时刻均未命中（±100 ms 内也没有 lead/oh 预测；全时间线 mono lead 仅 5 个预测、oh 30 个）→ `mono_coverage=none`；配对变化 `both->none`。这是**立体声同时给出被选/背景双方候选、但谱面票数冲突 3:2** 的具体例，也是单声道下混同时丢失双方的失败例。它同时说明“两者检出”只是声部存在证据，不等于能判断哪族该被采音；`ch` 虽也被 stereo 命中，但不属于 lead/oh 这个族对，其方向票另在同刻 `lead/ch` 与 `oh/ch` 族对中统计。

### 3.5 失败例与两输入逐对配对变化

`examples.csv` 第 3–8 行给出 6 个按固定规则（scope 顺序、时间、族对顺序）选出的失败例，均为一族一致、另一族纯背景的 `consistent` 族对：

| 行 | 失败类型 | 组/时刻 | 族对（a/b） | 方向票 a:b（选中） | 逐谱方向要点 | stereo | mono | 说明 |
|---:|---|---|---|---|---|---|---|---|
| 3 | `fail_stereo_only_background` | G6 `#025+0` | bass/piano | 0:4（piano） | 5KH/7KN/7KH/14KH→piano，5KN/14KN 无票 | 仅 bass（背景） | 仅 bass（背景） | 选中 piano 漏检，只检出背景 |
| 4 | `fail_stereo_none` | G6 `#025+0` | piano/ch | 4:0（piano） | 同上 4 谱→piano | 均无 | 均无 | 选中与背景都漏检 |
| 5 | `fail_stereo_both_to_mono_none` | G6 `#009+0` | lead/ch | 2:0（lead） | 7KH/14KH→lead，其余无票 | 两者 | 均无 | 下混丢失双方（ch 消失） |
| 6 | `fail_mono_only_selected_background_loss` | G6 `#008+0` | lead/snare | 0:4（snare） | 5KN/7KN/14KN/14KH→snare，5KH/7KH 无票 | 两者 | 仅 snare（选中） | 下混保留选中但丢失背景 |
| 7 | `fail_stereo_both_to_mono_only_background` | G2 `#016+0` | lead/kick | 1:0（lead） | 5KA→lead，7KA 无票 | 两者 | 仅 kick（背景） | 下混丢失选中 lead，反向偏向背景 |
| 8 | `fail_background_to_selected_shift` | G6 `#025+7/16` | piano/ch | 4:0（piano） | 5KH/7KN/7KH/14KH→piano | 仅 ch（背景） | 仅 piano（选中） | stereo 偏背景、mono 偏选中，两输入结论相反 |

**两输入逐对配对变化**（完整 5 scope × 4 vote_class × 3×3 状态在 paired_transitions.csv（本地材料），一致组按 selected/background 细分的 4×4 表在 paired_transitions_consistent_side.csv（本地材料），逐对变化在 `pairs.csv` 的 `paired_change` 列）。以 `G6+G2` 全部 2,486 对为例：

| stereo \ mono | mono both | mono only_one | mono none | 行合计 |
|---|---:|---:|---:|---:|
| stereo both | 276 | 967 | 501 | 1,744 |
| stereo only_one | 20 | 233 | 399 | 652 |
| stereo none | 0 | 15 | 75 | 90 |
| 列合计 | 296 | 1,215 | 975 | 2,486 |

一致组 `G6+G2`（1,893 对）中，stereo `both` 变成 mono `only_selected` 745 对、mono `none` 307 对、mono `only_background` 16 对；stereo `only_selected` 变成 mono `none` 274 对；stereo `only_background` 变成 mono `none` 62 对、mono `only_selected` 19 对；mono 相对 stereo 仅新增 20 对 `both` 及 15 对由 `none` 变 `only_one` 的少量恢复。总体上简单左右均值下混几乎单向损失双声部信息，且伴随少量方向翻转，不能把 mono 结果当作更干净的“偏好”测量。

## 4. 复算、测试与日志

从项目根目录 PowerShell 运行（先确认 `$d\source.zip` 与 `$d\libs` 存在）：

```powershell
$d = Join-Path $env:TEMP 'auto-first-time-eval'
$env:PYTHONPATH = "$d\libs;research"

# 只读核对终稿快照（闭合、列结构、固定分组基线）
py -B research/mix_choice_coverage.py

# 专项测试（12 项）
py -B -m unittest discover -s research -p test_mix_choice_coverage.py -v

# 全量研究与探针测试
py -B -m unittest discover -s research

# 原始 BMS 基线复算
py -B research/reproduce.py

# 原包两次独立新路径复算（目标目录必须不存在或为空，脚本拒绝覆盖；--out 绝不能指向 research/data）
py -B research/mix_choice_coverage.py --first-time "$d\source.zip" --out local/mix-choice-34/recompute-1 --raw-out local/mix-choice-34/recompute-1/raw
py -B research/mix_choice_coverage.py --first-time "$d\source.zip" --out local/mix-choice-34/recompute-2 --raw-out local/mix-choice-34/recompute-2/raw
```

主表构建命令（本次终稿写入新目录 `local/mix-choice-34/build` 与 `local/mix-choice-34/raw`，再由 build 表复制到 `research/data/mix_choice_coverage.csv`；脚本自身禁止写 `research/data`）：

```powershell
py -B research/mix_choice_coverage.py --first-time "$d\source.zip" --out local/mix-choice-34/build --raw-out local/mix-choice-34/raw
```

- **主快照**：[mix_choice_coverage.csv](data/mix_choice_coverage.csv)，40 数据行，4,661 字节，SHA-256 `696807f73649b8fea9e1ce77ba8ed0bb13a92e17cd4b32ff8294c6770ca25003`；与 `local/mix-choice-34/build/`、`recompute-1/`、`recompute-2/` 四份逐字节一致。
- **明细文件**（均在 local/mix-choice-34/raw（本地材料）；`raw/`、`recompute-1/raw/`、`recompute-2/raw/` 三份逐字节一致）：

| 文件 | 数据行 | 内容 |
|---|---:|---|
| `pcm_hashes.csv` | 3 | 三组代表谱 96 秒 float64 PCM 哈希与 29 号核对 |
| `pairs.csv` | 3,855 | 每唯一组时刻族对：逐谱方向、方向分类、两输入检出与覆盖、配对变化 |
| `pair_votes.csv` | 10,797 | 每族对每谱逐行方向票（含 `none` 无票） |
| `family_matching.csv` | 42 | 每组×输入×族参考/预测/命中/偏差 |
| `matched_onsets.csv` | 8,986 | 每参考起音（含背景）匹配与否及命中预测 |
| `predictions.csv` | 7,132 | 全部固定检测器输出与是否匹配参考 |
| `paired_transitions.csv` | 180 | 5 scope×4 vote_class×3×3 两输入覆盖转移 |
| `paired_transitions_consistent_side.csv` | 80 | 一致组两输入 4×4 状态转移（selected/background 细分） |
| `unknown_summary.csv` | 3 | 每组未知族排除统计 |
| `unknown_families.csv` | 15 | 每组未知族事件数与时刻数 |
| `examples.csv` | 7 | #013+3/8 具体例 + 6 个失败例 |
| `example_013_predictions.csv` | 4 | #013+3/8 两输入 ±100 ms 原始预测 |

- 实际执行退出码均为 **0**：构建见 logs/build.log（本地材料）；只读核对见 logs/check.log（本地材料）；专项 12 项见 logs/targeted-tests.log（本地材料）；全量 unittest 见 logs/full-unittest.log（本地材料）；`reproduce.py` 见 logs/reproduce.log（本地材料）；两次独立复算见 logs/recompute-1.log（本地材料） 与 logs/recompute-2.log（本地材料）；逐字节比对见 logs/recompute-compare.log（本地材料）；配置/哈希核对见 logs/config-hash.log（本地材料）；终稿哈希清单见 logs/final-hashes.log（本地材料）。
- 专项 12 项覆盖：重复采样族合并、双选无票、相反票、未知族排除、参考起音含背景与同族同刻合并；±25 ms 含边界（预测 25/75 ms 命中、24/76 ms 不命中）、匹配不复用、最大匹配数优先于最小偏差、最小绝对总偏差、确定性并列（早参考/早预测）、与穷举最优解随机对照；`(L+R)/2` 复制双声道；快照分母/票类/细分/scope 闭合与篡改拒绝；两输入同参考；原包两次独立复算逐字节一致与原始明细回聚闭合；已有目录、已有 raw 明细、`research/data` 及其子路径的防覆盖检查。

## 5. 局限与风险

- **已见音色**：检测器只用 First Time 原包采样库的合成混音训练，本次三组 96 秒混音也完全来自同一采样库；所有音色/采样均属“已见音色”，没有跨曲、跨音源或未见音色的测试。分族召回差异（如 `ch`、`lead`、`oh` 在 mono 下消失，`kick`/`snare` 满召回）可能混合了训练采样特征、阈值选择、混音密度与声道信息，不能外推到其他作品、录音或音色。
- **同曲开发诊断**：同一首 First Time、同一原包、已知精确时刻与谱面答案仅用于分组、方向票与事后分层；没有独立留出集、没有训练/验证/测试划分、没有调参或选择最优组/输入，也不比较不同阈值。时刻与族对高度相关（共享同一混音、同一组谱面和采样），没有置信区间或显著性检验；G1 只有单谱且可玩标志与 G2 不同，其“一致”是单票退化，不是跨谱共识。所有读数都是同曲开发诊断，不是泛化或因果结论。
- **声部存在与采音分离**：检测器命中只说明该族声学起音在 ±25 ms 内出现，不等于可听性、可演奏性、玩家注意或谱师意图；背景与可玩起音都参与同一参考匹配，`both` 只表示检测器分别命中了两个族，不表示两个声部都该被采音，更不能说明谱面为何选择某族。`only_selected` 多于 `only_background` 只反映当前固定检测器对各族起音的可检出性差异（例如背景族 ch/lead/oh 漏检），不能直接解释为“检测器偏好被选声部”或真人注意力规律；两者在统计上相关并不构成选择机制。
- **不比较未校准跨类分数**：`voice_audio.predict` 输出的 score 是未校准的线性/投票分数，不是概率，也不保证同类或跨类可比。本页只用固定阈值后的离散检出，不比较各族 score 大小、不做跨类排序或置信度解释；#013+3/8 表里的 score 仅作原始输出审计，不能据此说 oh 比 lead “更强”。`both`/`only_one`/`none` 是“各按自身固定阈值是否命中”的组合，阈值和类别先验差异本身会造成族间不对称。
- **口径边界**：窗口为 `#001–056` 96 秒，采样尾音在右端截断；±25 ms 匹配允许预测偏离精确起音，且一个预测只能配一个参考；同族预测峰最小间隔 50 ms（模型 `peaks` 参数），参考去重按精确帧时刻；并列按字典序确定性处理，不同并列规则可能改变少数命中归属，本次已固定并测试。mono 是对原立体声逐帧求均值后复制双声道，不是真实单声道混音/播放器下混，也没有压缩、限幅或声道相位处理；未知族（hoo/clap/scratch 等）虽被排除出族对端点，仍留在音频中并可能影响检测；`other` 是多个文件名的合并桶。
- **产物与权限**：计算脚本 [mix_choice_coverage.py](mix_choice_coverage.py)、专项测试 [test_mix_choice_coverage.py](test_mix_choice_coverage.py)、汇总快照 [mix_choice_coverage.csv](data/mix_choice_coverage.csv)、本地审计明细与日志 local/mix-choice-34（本地材料）。原包与模型仅本地使用，未修改旧文件/模型/默认配置，未提交、未外传。
