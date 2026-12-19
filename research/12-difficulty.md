# 选点难度与自动减采

[首页](../README.md) · [程序](difficulty.py) · [九谱评估](data/difficulty.csv) · [截取长度对照](data/difficulty_context.csv) · [鼓演奏对照](data/difficulty_control.csv)

## 试听最后 24 秒

无提示音（本地材料） · 标准档（本地材料） · 标准档加自动减采（本地材料） · 轻量档（本地材料） · 密集档（本地材料）

先分析 DJ AE《First Time》7K A 的 96 秒重混音，再截取末尾 24 秒。短提示音代表选点。两个标准档版本从片段第 11.5 秒起进入不同处理。音乐不变。全曲减采记录（本地材料）的时间以 #001 开头为零，减去 72000 ms 即试听时间。

## 用法

```powershell
py -B research/difficulty.py local/sections/tail.wav local/voices.npz local/example.csv --profile standard --preview local/example.wav
py -B research/difficulty.py local/sections/tail.wav local/voices.npz local/custom.csv --density 2.5 --spacing 150 --rest 5000 6500 --recovery --preview local/custom.wav
py -B research/focus.py local/custom.csv local/custom-focus.csv
```

可换成自己的本地音频。输出 CSV 与[选点程序](09-picks.md)兼容，同名 JSON 给出参数、减采建议区间和前后选点数。默认只报告建议，--recovery 才应用。--rest 仍可以直接指定毫秒区间，左闭右开。--density 和 --spacing 可分别覆盖档位默认值。单独分析上面的 10 小节示例可能没有自动建议。

| 档位 | 平均每秒目标 | 最短间隔 |
|---|---:|---:|
| light | 2 | 180 ms |
| standard | 3 | 100 ms |
| dense | 5 | 60 ms |

以上是单声部节奏负荷参数。实际难度还涉及键位、和弦和手部动作，目前未评价。先按目标密度和间隔选取候选。显式留白先扣除时长。自动减采随后只删除选点，保留区间内第一点，之后距离上次保留至少 2 秒才再次保留。CSV 的 recovery 表示由此删去。原先 spacing、budget 等标签描述初选阶段。

## 触发规则

每 250 ms 比较前三秒和后两秒。前段按键数达到三倍目标密度，后段仍有至少三个选点，且后段平均功率不超过前段的 67%，才考虑减采。后段同一检测族至少出现六次并占全部检测的 60%。同族持续满足条件，且功率不超过最初前段的 80% 时延长。功率按两声道样本平方均值计算。该规则允许使用未来信息，参数在观察该曲之后手工制定，尚未经过真人偏好验证。

## 结果和限制

在 7K A 标准档，间隔限制后有 288 个选点，尾奏 79 个。程序在 83.5–96 秒提出减采，应用后全曲 221 个，尾奏 12 个，时间和声部同时命中仍为 209 个。原谱尾奏只有两次效果音，当前模型的七类不含这类声音，两个版本都没命中它们。相同规则在 5K A 和 14K A 各删掉 67 个正确时刻。因此保留独立开关，不能从相同音乐唯一推断留白意图。

九谱表中 density 只改变密度并沿用 60 ms 间隔，spacing 再使用对应档位间隔，recovery 最后应用减采。F1 为两倍时间和声部共同命中数除以选点数与参考时刻数之和，按 ±25 ms 评估。全部 N/H 未触发。使用联合模型检查 [Groove 的 11 段测试演奏](07-hats-runs.md)，标准档也均未触发。这些录音只有 MIDI 声学参考，没有应当留白的人工标签。

同一尾奏按 7 种输入长度分别复算。只输入末 10 或 16 小节时未触发。固定全曲检测但重新分配选点，16 小节恢复触发，10 小节仍未触发。固定全曲选点后 7 种长度都触发，开始位置落在 83.393–84.107 秒。截取会改变整体响度归一化、选点预算和扫描网格，建议在全曲分析后截取试听。

## 复算

沿用[原包与模型](05-voices.md)和[扩展鼓演奏清单](07-hats-runs.md)。不上送音频。

```powershell
py -B research/difficulty_study.py "D:\BMS\first_time.zip" local/voices.npz local/difficulty-check.csv --listen local/difficulty
py -B research/difficulty_context.py "D:\BMS\first_time.zip" local/voices.npz local/context-check.csv
py -B research/difficulty_control.py local/groove local/voices-joint.npz local/drums-check.csv
py -B -m unittest discover -s research
```
