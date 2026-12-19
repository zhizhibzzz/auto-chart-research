# 开闭镲共存与误报控制

[首页](../README.md) · [旧模型](07-hats-runs.md) · [近邻复核](data/hat_verify.csv) · [加权训练](data/hat_negative.csv) · [无开镲录音误报](data/hat_negative_confusion.csv)

沿用[上轮固定清单](07-hats-runs.md)及 [Google Groove MIDI Dataset](https://magenta.tensorflow.org/datasets/groove)，Google LLC，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本轮用已有音频和 MIDI 提取频谱片段、重新训练、统计命中数。测试片段已用于先前误差分析，属于探索性复测。

## 为什么不能让开闭镲互斥

在 ±25 ms 范围内有闭镲伴随的开镲，十段训练录音为 18/345，原六段测试为 1/14，新增五段测试为 5/72。《First Time》7K A 则为 159/159。关掉所有与闭镲同刻的开镲会遗漏这首作品的全部正例。

## 两种处理

1. 近邻投票。取候选起音前 40 ms 至后 120 ms 的高频变化，与训练样本比较。11 个邻居中至少 6 个支持开镲时，新增五段只保留 6 次命中，误报为零。按训练鼓手轮流留出，以 F1 选择所需票数，最佳为 0，等于不启用过滤。原候选阈值沿用上一轮 0.46。此分支只作失败案例。
2. 加重闭镲负例。训练时给距闭镲不超过一帧、距所有开镲超过两帧的样本额外加 5 倍单位权重。一帧为 10 ms。其余规则不变，按训练鼓手留出重选 F0.5 阈值，得到 0.42。推理仍只输入音频。模型另六类权重、偏置、阈值和特征中心逐项相同。

| ±25 ms 下的命中 / 误报 | 旧 cautious | 加权 cautious |
|---|---:|---:|
| 原六段，14 次参考 | 11 / 123 | 11 / 71 |
| 新五段，72 次参考 | 41 / 126 | 38 / 38 |
| First Time，159 次参考 | 150 / 113 | 147 / 53 |

在原六段中没有开镲的四段录音里，与闭镲相邻的误报从 88 降至 36，其余误报从 19 增至 28。误报仍集中在少数演奏，且相较最初 joint 模型在原曲上的 145 次命中和 28 次误报，新增命中有限。保留新权重作为独立实验版本。

## 复算

按[上轮说明](07-hats-runs.md)准备原包和带扩展录音的目录。旧模型与新模型用不同输出名。

```powershell
py -B research/hat_verify.py local/groove "D:\BMS\first_time.zip" local/voices-hat-cautious.npz local/voices-verified.npz local/verify-check.csv
py -B research/hat_study.py local/groove "D:\BMS\first_time.zip" local/voices-joint.npz local/hat-negative.npz local/negative-check.csv --closed-weight 5
py -B research/hat_audit.py local/groove local/hat-negative-cautious.npz local/negative-confusion.csv
py -B research/voice_audio.py local/sections/tail.wav local/hat-negative-cautious.npz local/tail-hat-negative.csv
py -B -m unittest discover -s research
```
