# 15 · 先定时刻，再选声部

[节拍实验](14-pulse.md)里，标准档共同命中增加 36 次，密集档减少 27 次。这次先查清变化来自哪里，再尝试将连续性奖励移到选点之后。

## 节拍加权改变了什么

按同一份谱面的可打时刻配对，允许预测偏差 ±25 ms。若前后两次预测都命中同一参考时刻，即使检测时间略有偏移，仍归到保留时刻。一个时刻可以有多个正确声部。下表统计九谱总数，比较 context 在 audio 和 base 下的差异。

| 档位 | 新增时刻选对 | 移除时刻原先选对 | 保留时刻改对 | 保留时刻改错 | 净变化 |
|---|---:|---:|---:|---:|---:|
| 轻量 | 259 | 277 | 0 | 6 | −24 |
| 标准 | 175 | 141 | 3 | 1 | +36 |
| 密集 | 117 | 135 | 10 | 19 | −27 |

标准档的 36 次净增里，34 次来自更换时刻。密集档在更换时刻上净损失 18 次，在保留时刻上净损失 9 次。单独调整保留时刻的声部无法解释全部差异。

## 两阶段对照

选点始终遵守同档位的预算和间距。context 在选点时奖励相邻同声部，relative 只按归一化强度和可选的节拍加权选点。分别对两者锁定时刻后执行[声部路径搜索](voice_path.py)，得到 fixed 和 separate。搜索只用 ±25 ms 内的候选，每族取最强检测，最大化强度总和加上相邻同族且间距不超过 500 ms 的每次 0.15 分奖励。带 rest 标记的候选不参与，并阻断跨越它的奖励。没有候选落入的手动休止无法从 CSV 识别。

| 档位 | 节拍加权 | context | fixed | relative | separate |
|---|---|---:|---:|---:|---:|
| 轻量 | 关 | 1194 | 1194 | 1133 | 1165 |
| 轻量 | 开 | 1170 | 1170 | 1107 | 1117 |
| 标准 | 关 | 1752 | 1752 | 1644 | 1685 |
| 标准 | 开 | 1788 | 1788 | 1660 | 1712 |
| 密集 | 关 | 2620 | 2620 | 2603 | 2610 |
| 密集 | 开 | 2593 | 2593 | 2612 | 2624 |

[逐谱表](data/voice_path.csv)每行的增减均以同谱同档的 base/context 为参照。共同命中要求时间、声部都正确。标准档开节拍时，后置连续性奖励挽回了 52 次命中，仍落后联合选择 76 次。密集档开节拍时则领先联合选择 31 次。九份谱来自同一曲，不能据此自动按档切换策略。

[11 段独立鼓演奏](data/voice_path_drums.csv)继续按 MIDI 逐族一对一匹配。开启节拍后，context 到 separate 的轻量、标准、密集档分别为 590 → 590、854 → 852、1074 → 1074。这里没有人工选音标签。保留原默认设置。

## 运行

```powershell
py -B research/difficulty.py local/sections/tail.wav local/voices.npz local/path-input.csv --timing relative --profile dense --pulse
py -B research/voice_path.py local/path-input.csv local/path-output.csv
py -B research/voice_path_study.py local/groove "D:\BMS\first_time.zip" local/voices.npz local/voices-joint.npz local/path-check
py -B -m unittest discover -s research
```

示例结果（本地材料）保留 85 个选点，1290 ms 的 lead 改为 1280 ms 检出的 kick。onset_ms 始终是选点时间，detected_ms 记录候选来源。示例为单独分析短片段，不能直接代替整曲统计。
