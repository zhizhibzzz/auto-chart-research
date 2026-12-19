# 纯音频段落变化与减采对齐

[首页](../README.md) · [检测程序](structure.py) · [九谱段落](data/structure.csv) · [选点计分](data/structure_scores.csv) · [截取稳定性](data/structure_context.csv)

## 试听与使用

标准档（本地材料） · 原减采（本地材料） · 段落对齐后（本地材料）

以上均从 96 秒全曲处理结果截取最后 24 秒，短提示音标记选点。后两版约在试听第 10.4 秒开始出现差异。音频和原谱来源见 [First Time](02-evidence.md)。

```powershell
py -B research/structure.py local/sections/tail.wav local/structure/tail.csv
py -B research/structure.py local/sections/tail.wav local/structure/contrast.csv --method contrast
py -B research/difficulty.py local/sections/tail.wav local/voices.npz local/structure/short.csv --align --recovery
```

单独检测只需 NumPy、SciPy、SoundFile。start_ms、end_ms 为输入内毫秒，change 是变化分，level_db 是段内平均功率相对单位功率的分贝值。similar_to_ms 是此前频谱分布最接近的段落起点，similarity 为 1/(1+距离)，不是概率。只要有前段就返回最近者，低相似度并非主题再现证据。短片段示例可以识别边界，但没有减采建议。

--align 在同名 JSON 里附加段落和原提议时间。若已有减采提议，最多向前找 2 秒内的段首，且当前段比前一段低至少 1.5 dB、提议仍位于该段内、移动后不重叠，才提前开始。没有提议时不会创建新提议。仍需 --recovery 才会更改选点。这两个选项默认均关闭。

## 结构和选择分开检验

texture 将音频转到 16 kHz，每 50 ms 求各声道功率谱的均值，再按对数频带聚合。比较切点前后 1.5 和 3 秒的均值差，寻找局部峰，合并相邻频谱均值和标准差相近的段落。没有输入 BPM、谱面、小节长度或标签。

7K A 的第 49 小节约从 82.286 秒开始。7 种截取长度换算回全曲后，最接近该位置的边界为 82.393–82.429 秒，均晚约 107–143 ms。只有 5 种输入原本提出减采，它们的起点从 83.500–84.179 秒收窄到 82.393–82.429 秒。该指标只针对已知尾奏，不能解释为全曲边界准确率。

尾奏与开头 8 小节频谱最接近。独立复核相对帧和采样名，7K A 尾奏 98 次触发中有 96 次也在开头出现，另两次为效果音。尾奏与前 8 小节保留 97 次共同触发，底鼓、拍手、开闭镲等退出。保留相同的旋律不要求保持相同的演奏密度。

标准档对齐后，7K A 尾奏从原减采的 12 个点降到 7 个，全曲共同命中仍是 209 个。5K A 和 14K A 在同一尾奏上各额外损失 5 个正确选点。结构变化可以定位减采起点，无法单独决定是否应该减采。

## 独立鼓录音拼接对照

沿用 [Groove 演奏清单](07-hats-runs.md)，来源为 Google LLC 的 [Groove MIDI Dataset](https://magenta.tensorflow.org/datasets/groove)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。截取、重采样、统一均方根，片段两端加 20 ms 淡入淡出。11 段录音按不同鼓手组成 100 个 A–B–A 有序组合，每段 8 秒。按已知编辑位置 ±0.5 秒计分。另做 11 个 A–A–A 对照。原录音可能有内部变化，未命中编辑点的检测不能一概解释为听觉错误。

| 方法和原录音截取范围 | 200 个编辑点中命中 | 检测总数 | 恰好识别两处且无额外切点的组合 | 重复对照切点 |
|---|---:|---:|---:|---:|
| [texture，1–9 秒](data/structure_control.csv) | 104 | 438 | 0 | 45 |
| [contrast，1–9 秒](data/structure_contrast.csv) | 106 | 229 | 28 | 12 |
| [contrast，10–18 秒](data/structure_later.csv) | 88 | 233 | 16 | 11 |

contrast 是观察第一批误报后添加的探索性对照，逐帧去掉各频带共同均值，使用 2 和 4 秒窗、更宽的峰间距及不同阈值。只有恰好分出三段的组合才评价首尾相似性，分别为 28/28 和 16/16。首尾使用相同音频副本，不能证明可识别重新演奏的主题。后一批片段与前一批时间不重叠，但来自相同录音。暂不自动选择模式。

## 复算

```powershell
py -B research/structure_study.py "D:\BMS\first_time.zip" local/voices.npz local/structure-check --listen local/structure
py -B research/structure_control.py local/groove local/texture.csv
py -B research/structure_control.py local/groove local/contrast.csv --method contrast
py -B research/structure_control.py local/groove local/later.csv --method contrast --offset 10
py -B -m unittest discover -s research
```
