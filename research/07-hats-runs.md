# 开镲误报与同类起音追踪

[首页](../README.md) · [新增来源](data/hat_sources.csv) · [开镲逐段结果](data/hat_eval.csv) · [连续起音计分](data/voice_runs.csv)

## 开镲检测

继续使用 [Google Groove MIDI Dataset v1.0.0](https://magenta.tensorflow.org/datasets/groove)，Google LLC 按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。实验取出 MIDI 起音、重采样音频并汇总检测结果。沿用[上轮数据](06-groove.md)，另按开镲数量挑选有配对录音的四段训练和五段测试演奏。新增测试偏向开镲丰富的段落，且三段来自相同曲型。录音之前未测过，鼓手已出现在上轮测试集中。训练与测试鼓手仍分离。

原 joint 模型的开镲阈值为 0.22。此前 14 个测试起音附近的分数都没有达到阈值。训练集中 49 个起音也只有 3 个达到阈值，提示应一起检查训练目标和阈值。本轮只计触发时间。

新模型只改开镲输出，另六类参数逐项核对不变。沿用原四段合成材料，加入十段训练鼓演奏。正例中心帧目标为 1，相邻两帧各为 0.5，样本权重为 1 加目标的五倍。岭惩罚系数 100，截距不惩罚。三位训练鼓手轮流留出，用留出分数合并计数，在 0.01 至 1.00 间每隔 0.01 选择阈值。校准使用 10 ms 量化的参考，最终评估使用原 MIDI 时间。

| ±25 ms，命中数 / 误报数 | 原六段，14 次 | 新五段，72 次 | First Time 7K A，159 次 |
|---|---:|---:|---:|
| joint，原模型 | 0 / 57 | 14 / 19 | 145 / 28 |
| adapted，按 F1 选 0.36 | 11 / 243 | 49 / 258 | 158 / 225 |
| cautious，按 F0.5 选 0.46 | 11 / 123 | 41 / 126 | 150 / 113 |

cautious 是看到第一版的误报后追加的探索。原六段中找回的 11 个起音都来自鼓手 9，鼓手 5 的两次仍漏检。在原六段中没有开镲标注的四段里，cautious 仍有 107 次误报，其中 87 次集中在鼓手 8 的流行乐段。暂不切换模型。[误报核查](data/hat_confusion.csv)显示，107 次中有 88 次在闭镲类参考前后 25 ms 内，其中鼓手 8 的 87 次全部与 MIDI 42 同步。这里按每次预测查找邻近事件，不做因果推断。另两段没有闭镲标注，合计 19 次误报需要另查。

## 连续起音

[追踪脚本](voice_runs.py)按采样族分别连接时间相邻的触发，间隔大于指定毫秒数才切段。保留孤立点。run_id 仅在本文件有效，position 是片段内序号，length 是起音数，last_onset_ms 是最后一次触发时刻。它不表示余音终点，也无法区分同类乐器的不同演奏者。

计分使用固定 joint 模型，每类分别按时间顺序在 ±25 ms 内一对一配对。只有一条预测连接的两个端点都命中，且对应参考起音也相邻并满足间隔，才计一次正确。跳过中间一次或中途插入一次都不能算正确。评估表同时保留 250、500、1000 ms 三种定义，改变间隔也会改变参考集合。

500 ms 下，First Time 7K A 命中 834 条，预测 1,227 条，参考 1,555 条。十一段独立鼓演奏合计命中 496 条，预测 953 条，参考 1,742 条。分母包括非鼓类误报形成的连接。该指标衡量连续起音恢复，不能替代人类选择或注意力轨迹。

## 复算

沿用[前一轮环境](06-groove.md)。新清单与原清单合计对 21 对文件逐一检查 SHA-256。模型输出请使用独立路径。

```powershell
py -B research/groove_data.py local/groove --extra
py -B research/hat_study.py local/groove "D:\BMS\first_time.zip" local/voices-joint.npz local/voices-hat.npz local/hat-check.csv
py -B research/hat_audit.py local/groove local/voices-hat-cautious.npz local/hat-confusion.csv
py -B research/voice_runs.py evaluate local/groove "D:\BMS\first_time.zip" local/voices-joint.npz local/runs-check.csv
py -B research/voice_runs.py link local/tail-voices.csv local/tail-runs.csv --gap 500
py -B -m unittest discover -s research
```

本机尾奏示例（本地材料）沿用最初 voices.npz 的独立 WAV 推理结果，含前两小节，仅演示输出格式。上表的追踪评估统一用 joint 全段推理。


