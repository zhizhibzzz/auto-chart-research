# 按局部重复情况切换采音偏好

[首页](../README.md) · [程序](focus.py) · [主实验](data/focus.csv) · [分段](data/focus_sections.csv) · [联合模型](data/focus_joint.csv) · [纯鼓对照](data/focus_control.csv)

## 同一段回听

原混音（本地材料） · 突出原选择（本地材料） · 突出动态选择（本地材料） · 逐点对照（本地材料）

DJ AE《First Time》7K NORMAL 第 25–32 小节。先锁定选点和声部，之后回查同族采样以制作试听。42 个选点里有 8 个改变选择，其中 3 个在 ±25 ms 内找不到对应采样。这 3 个点两版都不额外叠加，原混音保留。其余 39 个时刻使用统一增益突出选中声音，实际能听到 5 处策略变化。试听窗口按选点截取，分段计分按匹配到的参考时刻分组，边界附近会有一个点的差异。全表计分包含找不到采样的预测。

## 方法与使用

输入 [pick_audio.py](09-picks.md) 的完整候选 CSV。每个选点比较保留原选择与[偏旋律选择](10-rerank.md)。时间戳固定，候选只取前后 25 ms。动态策略属于可选的离线启发式，未替换默认入口。

- 当偏旋律候选为钢琴、主旋律或低音时，在前后 800 ms 内统计同族其他起音组数 n。将 n/4 和候选相对原选择的强度比分别截到最大 1，相加再减 1.55。没有这三类候选时证据为 −1。
- original 始终保留原选择，tonal 始终执行偏旋律策略，isolated 只看当前证据是否为正。dynamic 使用动态规划，最大化采用偏旋律状态的证据总和，每次切换扣 0.8。相邻选点相距超过 1 秒或中间存在标记为 rest 的候选时重启。显式留白中若没有任何检测记录，程序不能从 CSV 恢复该留白边界。
- policy 表示该点采用的策略，changed 表示最终声部是否改变。segment 为连续策略段的序号，support 为同族邻近次数，evidence 为上述启发式分值。它们无法直接说明音乐乐句边界或听者注意力。策略切换数与实际声部切换数也应分开理解。

## 复核结果

使用原七类检测器，九份谱面分别以每秒 2、3、5 个选点做对照。动态策略相对原选择在 27 组中提高了 25 组，另 2 组均为 7K ANOTHER，每秒 2 和 3 个选点各少命中 3 次。全部谱面来自一首作品，且策略在看到上一轮错选后设计，这些组合不能作为独立泛化检验。

| 每秒 3 次，时间与声部同时命中 | 保留原选择 | 固定偏旋律 | 逐点判断 | 动态切换 |
|---|---:|---:|---:|---:|
| 7K NORMAL | 181 | 187 | 193 | 193 |
| 7K HYPER | 205 | 220 | 227 | 217 |
| 7K ANOTHER | 210 | 207 | 208 | 207 |

NORMAL 上动态策略修正 12 处，改错 0 处。逐点判断修正 36 处，改错 24 处。两者净收益相同，策略切换从 96 次降到 8 次。HYPER 上这种平滑损失 10 次命中。当前模型使用同一混音会产生同一条选择路径，没有难度意图输入，无法自动区分同音频的不同编排要求。

在 [Groove](06-groove.md) 的 11 段测试鼓录音里统计误选 bass、piano、lead 的次数。用原检测器时，保留原选择为 712/920，动态为 716/920。改用联合检测器，二者均为 0/952，固定偏旋律为 62/952。该对照只检查误选非鼓类，不能据此认定选中的鼓类都正确。换用联合检测器后，原曲每秒 3 次的 7K N/H/A 动态策略相对各自基线只增加 1、0、0 次命中。保留检测器和策略两个独立配置，暂不推广为通用默认模式。

## 复算

依赖和数据准备见[七类模型](05-voices.md)与[扩展鼓演奏清单](07-hats-runs.md)。音频来源及授权说明沿用对应实验。表内计分沿用[固定选点口径](10-rerank.md)。首次运行需已有上一轮模型、权重与检测 CSV。

```powershell
py -B research/focus.py local/tail-picks.csv local/tail-focus.csv
py -B research/focus.py local/tail-rest.csv local/tail-rest-focus.csv
py -B research/focus_study.py "D:\BMS\first_time.zip" local/voices.npz local/focus.csv local/focus_sections.csv
py -B research/focus_study.py "D:\BMS\first_time.zip" local/voices-joint.npz local/focus_joint.csv local/focus_joint_sections.csv --new-detector
py -B research/focus_control.py local/groove local/focus_control.csv local/voices.npz local/voices-joint.npz
py -B research/rerank_listen.py "D:\BMS\first_time.zip" local/voices.npz local/focus --dynamic
py -B -m unittest discover -s research
```
