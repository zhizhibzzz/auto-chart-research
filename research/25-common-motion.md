# 25 · 共同参考位移验证

## 目的与来源

本号记录同作者单曲 Metal madness 的共同参考位移实验。输入沿用[第20号](20-target-frames.md)与[第21号](21-guitar-teacher.md)在训练曲拟合的四套权重，推理只读普通立体声混音，不读分轨或谱面标签。参考集由第21号的两条单轨 flux 路径构造，再按 [common_motion.py](common_motion.py) 剔除首尾各 1 秒，得到吉他独有 264 个参考点和伴奏独有 257 个参考点。两套参考只是单轨检测路径的差集代理，不是谱面标签、声部真值或人耳注意力标签。

原始汇总见 [common_motion.csv](data/common_motion.csv)（48 行）。主表仅取 `source=guitar` 的 ±50 ms 行。各模型的原路径不同，但同一组内的参考点对四个模型完全相同。

## 计数口径

对每个参考点 `t` 和位移 `d`（取 -50 或 +50 ms），`original_shifted` 统计原混音路径是否落在 `t + d ± 15 ms`，`changed_shifted` 统计仅移动吉他后的重选路径是否落在同一窗口，`original_here` 统计原路径是否落在 `t ± 15 ms`。命中容差统一为 ±15 ms。`paired_moved` 是同一参考点、同一方向下同时满足 `original_here` 与 `changed_shifted` 的观测数。`n` 是各组参考点数，分母为两个方向的观测总数 `2n`，吉他独有组两方向合计 528 个观测，伴奏独有组两方向合计 514 个观测。

表1 `source=guitar` 正负 50 ms 合并结果

| 组 | 模型 | original_shifted→changed_shifted | 净差/2n（百分点） | paired_moved/original_here |
|---|---|---:|---:|---:|
| guitar_unique | frame | 46→49 | +0.57 | 0/40 |
| guitar_unique | displaced | 56→60 | +0.76 | 6/62 |
| guitar_unique | teacher | 43→99 | +10.61 | 28/72 |
| guitar_unique | muted_negative | 68→81 | +2.46 | 19/56 |
| backing_unique | frame | 17→13 | -0.78 | 0/152 |
| backing_unique | displaced | 7→5 | -0.39 | 1/146 |
| backing_unique | teacher | 17→28 | +2.14 | 13/258 |
| backing_unique | muted_negative | 30→23 | -1.36 | 5/96 |

净差为 `changed_shifted - original_shifted`，再除以 `2n` 并换算为百分点。四模型在吉他独有组的双向平均净差均为正，`teacher` 从 43 升至 99，净增 `56/528 = 10.61` 个百分点，但 `paired_moved/original_here` 仅为 28/72。也就是说 72 个原命中观测槽中只有 28 个在移动后窗口也命中，99 个 `changed_shifted` 观测中有 71 个原点未命中，不能把这 71 个观测当作 71 个新识别声部。伴奏独有组的 `teacher` 从 17 升至 28，净增 `11/514 = 2.14` 个百分点，提示该模型仍保留非目标响应。其余三模型在伴奏独有组均下降。

## 方向重复与对照

每个参考点在 `d=-50` 与 `d=+50` 两个方向各观测一次，两次观测共享同一批参考点和同一原路径。528 与 514 均为重复观测槽数量，不是 528 个或 514 个独立样本，两个方向也不构成独立验证。本文只做描述性汇总，不据此构造置信区间或作显著性检验。

`source=both` 是两轨同移的整体平移对照，不计入主表。48 行中 `source=both` 共 16 行，其 `changed_shifted` 全部等于 `original_here`，说明整体平移只是把原位命中搬到位移窗口，不能解释为模型跟随了哪条分轨。另按[第22号](22-stem-motion.md)的间距说明，路径最小间距为 100 ms，而 `t ± 15 ms` 与 `t + d ± 15 ms` 两窗口的最大跨距为 80 ms，同一重算路径不能同时命中两窗，因此同一参考的两窗同时命中数必为 0。本表没有单列该计数。

## 与第23、24号的区别

[第24号](24-teacher-motion.md)以各模型自身原路径选点为锚点，各模型锚点集合和分母不同，报告重算路径落在 `t + d ± 15 ms` 或 `t ± 15 ms` 的 `moved`、`stationary` 与 `neither`。本号固定同一套共同参考，比较原路径与位移后路径在同一参考窗口的命中，分母统一为两方向观测数。两号的 `moved`、`stationary` 与本号的 `changed_shifted`、净差不是同一指标，不能直接对比或互相替代。

[第23号](23-grid-null.md)把完整路径相对自身参考的实际命中与 10 ms 网格全枚举错位零分布比较，命中容差为 ±25 ms，且 13369 个高度相关平移不是独立样本。本号是吉他单轨 ±50 ms 位移后的路径重选变化，容差为 ±15 ms，不是网格错位零分布，也不构成显著性检验，不能与第23号的均值或分位混用。

## 解释边界

邻近命中只表示重算路径落入位移窗口或原位窗口，没有匹配波形、起音身份、音高或声部，不能称为吉他识别提升，也不是声部准确率或真人注意力标签。本号仅覆盖同作者单曲验证，参考为单轨 flux 路径代理，未做跨作者验证，未收集真人听辨，不改变既有模型、默认连续性奖励 0.15 或现行方案。这里只报告 Metal madness 单曲结果，不报告任何尚未完成的外部实验。

## 复算命令

以下命令从项目根目录运行，使用第20号所述的已有临时依赖与原包 `local/sectoid.tar.gz`。所有输出须指向尚不存在的路径，[common_motion.py](common_motion.py) 会拒绝覆盖已有 CSV。

```powershell
$env:PYTHONPATH="$env:TEMP\auto-first-time-eval\libs;research"
py -B research/target_frames.py local/sectoid.tar.gz local/frame-validation-repeat-25
py -B research/guitar_teacher.py local/sectoid.tar.gz local/frame-validation-repeat-25/weights.npz local/guitar-teacher-repeat-25
py -B research/common_motion.py local/sectoid.tar.gz local/frame-validation-repeat-25/weights.npz local/guitar-teacher-repeat-25 local/common-motion-repeat-25.csv
```

已从验证曲原始分轨重新执行七种输入的全曲推理，使用第 20 号归档权重及第 21 号独立重训的吉他监督权重和路径。输出写入新的临时 CSV，48 行结果与[归档表](data/common_motion.csv)的 SHA-256 一致。表 1 另按归档数据独立汇总核对。
