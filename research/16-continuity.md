# 16 · 候选越密，是否越该降低连续性奖励？

[上一轮](15-voice-path.md)发现，完全推迟声部选择会损失不少标准档命中。本轮仍在选点时奖励连续声部，只改变奖励大小。

**保留固定 0.15 为默认值。** 开启节拍的密集档里，局部调整比默认多命中 41 次，但全曲统一使用相同平均奖励多命中 57 次。关闭节拍的标准档里，局部调整在九谱上全部下降。

## 如何计算

[选音器](pick_audio.py)先排除手动休止内的候选，按时间排序。距一组首个候选不超过 25 ms 的检测合并计数，防止同刻多个声部被当成多次起音。每个候选在前后各一秒内统计组首数量 n，包含边界。相邻入选同族且间隔不超过 500 ms 时，根据后一个候选计算奖励。

- context 固定加 0.15，relative 不加。
- local 加 `0.15 × 8 / max(8, n)`。两秒内不超过八组时保持原值，十六组时减半。阈值为实验设定，曲首尾窗口没有补齐。
- mean 使用所有可选候选的 local 奖励算术平均值。它匹配候选平均奖励，最终路径获得的奖励总量仍会不同。

这里测量的是检测器给出的候选密度，可能受漏检和误检影响。N/H 的平均奖励约为 0.0872，A 约为 0.0748。独立鼓演奏为 0.1180–0.1500。

## 结果

[九谱逐项对照](data/continuity.csv)沿用 ±25 ms 时间与声部共同命中，按同一档位和节拍开关下的 context 分解增减。九谱共享一首曲子，表中为九谱加总。

| 档位 | 节拍 | context | relative | mean | local |
|---|---|---:|---:|---:|---:|
| 轻量 | 关 | 1194 | 1133 | 1198 | 1195 |
| 轻量 | 开 | 1170 | 1107 | 1160 | 1199 |
| 标准 | 关 | 1752 | 1644 | 1720 | 1709 |
| 标准 | 开 | 1788 | 1660 | 1749 | 1761 |
| 密集 | 关 | 2620 | 2603 | 2618 | 2644 |
| 密集 | 开 | 2593 | 2612 | 2650 | 2634 |

开启节拍的密集档中，local 比 context 在换时刻上净增 24 次，在保留时刻上净增 17 次。5K A 少命中 21 次，7K H 多命中 20 次。关闭节拍的标准档则分别损失 21 和 22 次。总数会掩盖谱面差异。

[11 段独立鼓演奏](data/continuity_drums.csv)以 MIDI 敲击逐族计分。local 与 context 的六组汇总中，仅关闭节拍的标准档从 851 增至 852，其余持平。鼓演奏不能提供谱师偏好的验证。

## 使用与复算

在 [difficulty.py](difficulty.py) 里选用 `--timing local` 或 `--timing mean`。省略该参数沿用 context。复算使用[扩展 Groove 数据](07-hats-runs.md)和本地模型，输出目录写入两张 CSV。

```powershell
py -B research/difficulty.py local/sections/tail.wav local/voices.npz local/density-local.csv --profile dense --pulse --timing local
py -B research/continuity_study.py local/groove "D:\BMS\first_time.zip" local/voices.npz local/voices-joint.npz local/continuity-check
py -B -m unittest discover -s research
```
