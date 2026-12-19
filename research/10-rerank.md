# 固定选点，比较声部排序

[首页](../README.md) · [逐谱指标](data/rerank_eval.csv) · [48 处错选逐项复核](data/rerank_cases.csv) · [重排程序](rerank.py)

## 先听同一段

DJ AE《First Time》7K N 第 25–32 小节，约 13.7 秒。原始混音（本地材料） · 突出原策略（本地材料） · 突出偏旋律策略（本地材料） · 原策略单听（本地材料） · 偏旋律单听（本地材料） · 逐点记录（本地材料）

先只用全长混音做选点和排序，之后才在原谱全部音频触发里找 ±25 ms 内最近的同族采样。42 个时刻中，偏旋律有 6 个找不到对应采样。两版都只突出其余 36 个时刻，其中 26 个选择不同。audible 为 0 表示未额外叠加该采样，原始音乐仍保留。两版采用同一增益，选中声音额外叠加一次。试听只用于比较差异，不能把筛掉的六处从模型评价中排除。普通音频输入没有分轨，不能直接生成这种单听效果。

## 结论

保持 [原 context 策略](09-picks.md) 为默认。把 objeCraft 的采样共现规则直接迁到七个宽泛声部族，在 27 个谱面与密度组合中仅 7 个提高，17 个下降，3 个持平。偏旋律在 17 个组合提高，9 个下降，1 个持平。三种密度及九谱共享音源，不能当作独立曲目。偏旋律和偏打击是在检查错选后追加的偏好实验。

每秒 3 个选点，7K N 共 288 处，243 处时间命中，229 处可在检测候选中找到正确声部。原策略选对 181 处。48 个可修正时刻里，26 处选了开镲而原谱只取钢琴，10 处选了底鼓而原谱只取主旋律。第 25–40 小节占 32 处。

| 策略 | 7K N 修正 / 改错 | N 命中 | H 命中 | A 命中 |
|---|---:|---:|---:|---:|
| 原策略 | 0 / 0 | 181 | 205 | 210 |
| 按相对强度 | 5 / 9 | 177 | 202 | 206 |
| 迁移排序 | 3 / 13 | 171 | 195 | 210 |
| 相对强度加迁移分 | 2 / 4 | 179 | 203 | 210 |
| 偏旋律 | 36 / 30 | 187 | 220 | 207 |
| 偏打击 | 1 / 62 | 120 | 143 | 188 |

每次重排保留选点时间，备选必须距选点不超过 25 ms，排除显式留白。评分时还要求该检测距最近参考时刻不超过 25 ms。changed 计所有改选，fixed、lost 只统计时间和声部同时命中的变化。原始音频检测器用过同曲采样，不能据此推断独立发行歌曲表现。

## 使用与复算

对 [选点程序](pick_audio.py) 导出的完整 CSV 操作，保留未入选候选。默认 original 不换声部。tonal 优先 piano、lead、bass，drums 优先其余四类，偏好内优先保留原选择。strength 取最大相对强度，transfer 用迁移分，blend 等权相加。onset_ms 是固定选点，detected_ms 是实际检测位置，两个字段不能互换。ranking_score 仅用于本题同模式排序。

```powershell
py -B research/rerank.py local/tail-picks.csv local/tail-ranked.csv --mode tonal
py -B research/rerank.py local/tail-rest.csv local/tail-rest-ranked.csv --mode tonal
py -B research/fit_rerank.py "D:\BMS\objeCraft" local/rerank-check.json
py -B research/rerank_study.py "D:\BMS\first_time.zip" local/voices.npz local/rerank-eval.csv local/rerank-cases.csv
py -B research/rerank_listen.py "D:\BMS\first_time.zip" local/voices.npz local/rerank
py -B -m unittest discover -s research
```

权重（本地材料）来自[固定来源](02-evidence.md)中 16,786 个单选样本，沿用[七维特征与岭回归](04-experiments.md)，本次对全部入选谱面拟合。训练时用已知可打时刻和采样身份，迁移时只用混音推断的选点和声部族。未落在选点附近的候选按 25 ms 窗聚合。局部范围用 4 秒和 250 ms 近似训练时的两小节和八分之一小节。身份粒度、节奏尺度和有键标签都发生变化，当前实验无法将损失单独归因于其中一项。
