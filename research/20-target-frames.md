# 20 · 目标帧排序、伴奏位移增广与跨作者复测

## 方法与边界

[target_frames.py](target_frames.py)沿用[第19号](19-sectoid.md)的10 ms音频帧特征与路径求解器：40 ms Hann窗、中/侧声道对数频带能量及多时移上下文，仅在普通立体声混音 `(吉他轨+伴奏轨)/2` 上推理。基线 `flux` 以5 ms步长的频谱峰作候选、按峰强度排序；`frame` 用最高档（MIDI基音高96）谱点在帧中心 ±25 ms 内有无落点作二分类标签，在训练曲原混音上拟合岭回归（正则0.01）后对所有10 ms帧打分；`displaced` 在训练时额外加入伴奏轨相对吉他轨平移 ±80 ms 的混音（标签不变）。`*_sparse` 把学习分数限制在 `flux` 峰候选上。flux 和两种 sparse 方案共用频谱峰候选，frame 和 displaced 使用所有 10 ms 帧。各方法预算均为每秒 3 点，最小间距 100 ms。[本实验的路径求解](sectoid_study.py)只比较时间，连续性奖励设为 0。引擎默认值 0.15 未改。

**监督与输入边界**：谱面标签监督的是“此刻是否有谱点”，不是音高、声部或“玩家在听什么”；训练曲的分轨只用于构造训练混音，验证与外部评估的分轨只用于诊断对照，推理时一律不输入分轨、不使用谱面标签。评估用谱面是参照，不是听觉注意力真值。外部评估曲目不参与训练、标准化或调参。

## 合成峰与实曲局部最强峰

[attack_delay.py](attack_delay.py)在已知起音的合成信号与训练/验证曲上，记录 ±50 ms窗内频谱峰局部最大相对参照的偏差；下表为[attack_delay.csv](data/attack_delay.csv)摘录（单位 ms，早/晚按 ±25 ms 外计数）：

- 合成 click / noise / tone / ramp：中位偏差 -4.32 / -2.234 / -3.912 / -2.415，p10–p90分别约 -6.26至-2.39、-4.40至-0.25、-5.91至-1.93、-4.40至-0.43；100/100可用，早/晚均为0，峰检测本身存在约2–4 ms的系统提前（受5 ms网格影响）。
- 实曲混音局部最强峰却多落在参照之后：训练曲 Escape from chaosland 中位 26.229（晚524/806、早111），Feelings 中位 27.631（晚370/591、早54）；验证曲 Metal madness 混音中位 40.0（晚340/483、早38）。同一验证曲吉他轨中位 5.0（晚102、早66），伴奏轨中位 40.0（晚357、早48）。训练曲单独分轨也呈同向晚偏（guitar 中位20–22、backing 26–28）。这些峰表示搜索窗内最大的正向频谱变化，未必对应目标声部的起音，无法区分演奏时差、谱面基准偏移与检测延迟。

## 分组与跨作者结果

训练固定 Sectoid 的 Escape from chaosland、Feelings；验证为同作者 Metal madness；外部评估为另一作者的 Muldjord（El Senator）四曲 armygeddon、chaos_god、internal_degeneration、mutilated_mime，各含60/72/84/96四档共16谱。外部四曲同作者，仍不等于多作者泛化。±25/±50 ms一对一匹配，以下为逐谱F1的宏平均（0–1原值）：

| 外部16谱宏平均 | ±25 ms | ±50 ms |
|---|---:|---:|
| flux | .5461 | .5802 |
| frame_sparse | .2941 | .4135 |
| frame | .2657 | .5214 |
| displaced_sparse | .2604 | .3639 |
| displaced | .2148 | .4403 |

最高档96（四谱）复核结果：

| 方法 | 验证 25 | 验证 50 | 外部 25 | 外部 50 |
|---|---:|---:|---:|---:|
| flux | .0416 | .5317 | .5255 | .5557 |
| frame_sparse | .1466 | .5580 | .3058 | .4229 |
| frame | .4880 | .5427 | .2643 | .5093 |
| displaced_sparse | .1357 | .4967 | .2890 | .3911 |
| displaced | .4092 | .5011 | .2272 | .4561 |

验证曲的严格计分优势没有迁移。外部四曲在最高档与两种容差下均为 `flux` 高于 `frame` 和 `displaced`，全16谱宏平均亦然；`displaced` 相对 `frame` 在外部反而下降，±80 ms位移增广未改善跨作者严格命中。放宽容差后逐帧模型的 F1 上升，仅凭这一点无法区分时机偏差与选错声部。逐档数据见[frame_validation_timing.csv](data/frame_validation_timing.csv)与[frame_external_timing.csv](data/frame_external_timing.csv)。

## 移除分轨对照与失败原因

[frame_validation_controls.csv](data/frame_validation_controls.csv)与[frame_external_controls.csv](data/frame_external_controls.csv)报告两种对照：将混音替换为去掉吉他或去掉伴奏的整轨，并按**整曲RMS**缩放到原混音水平；`mean_drop`/`reduced`在原有固定点上比较原始分数与新分数（正为下降，reduced为分数下降的固定点数），`retained25`是重新求解路径后与原选点 ±25 ms 的重合数。**固定点移除分数与重选后保持率不是同一指标**：重选会换点并维持预算，保持率可能不低而固定点评分已变。

验证曲（预算431点）结果：

| 方法 | 对照 | selected | mean_drop | reduced | retained25 | hits25 | hits50 |
|---|---|---:|---:|---:|---:|---:|---:|
| frame | no_guitar | 431 | -0.096353 | 94 | 360 | 225 | 241 |
| displaced | no_guitar | 431 | -0.059691 | 121 | 304 | 200 | 223 |
| frame | no_backing | 431 | 0.552624 | 410 | 102 | 191 | 299 |
| displaced | no_backing | 431 | 0.321909 | 380 | 127 | 184 | 310 |

移除吉他后 `frame` ±25 ms仍命中225，高于原混音同容差的223（原混音±50 ms为248）；`displaced` 移除吉他后±25 ms为200（原混音187），±50 ms为223（原混音229）。外部四曲同样对移吉他几乎无下降甚至略升（frame mean_drop -0.154至+0.0005，displaced -0.019至+0.030；retained25为287–479，各曲预算550–670点），而移伴奏使固定点评分大幅下降且重选后保持率低（frame retained25 160–243点，reduced 547–646）。这构成失败案例：模型分数更多依赖伴奏而非吉他，且验证单曲的最优方法在外部反向；不能据此认定模型跟随了吉他，也不能把整曲RMS匹配当作感知等响度——它忽略频率加权与人耳响度、动态和掩蔽。未收集真人听辨。

## 结论

维持默认连续性奖励0.15不变，不替换现行默认；不认定模型跟随吉他。伴奏相对位移（±80 ms）只保留为后续开发复测假设，需在新作者留出集与独立听辨中重新验证，不得回写为验证结论。合成峰与实曲晚偏说明需要独立估计检测延迟与谱面偏移。

## 复算与听辨

使用已有临时库环境；以下命令从项目根目录运行，输出均为新路径，请使用尚不存在的目录，包括模型输出目录。原包本地已有，不需联网；读取器会核对 SHA-256（Sectoid `9022f68e…a7e5e43c7`，Muldjord `321c0f67…35468c7`）。

~~~powershell
$env:PYTHONPATH="$env:TEMP\auto-first-time-eval\libs;research"
py -B research/attack_delay.py local/sectoid.tar.gz local/frame-attack-repeat.csv
py -B research/target_frames.py local/sectoid.tar.gz local/frame-validation-repeat
py -B research/target_frames.py local/sectoid.tar.gz local/frame-external-repeat --external local/muldjord.tar.gz
py -B research/target_listen.py local/sectoid.tar.gz local/frame-validation-repeat/weights.npz local/frame-listen-repeat
~~~

验证曲30–45秒试听：原混音（本地材料） · A（本地材料） · B（本地材料） · C（本地材料） · 吉他轨（本地材料） · 伴奏轨（本地材料）。A/B/C为原混音上叠加相同点击音的三种随机排列版本，键在同目录 `key.csv`，请先记录盲听再查看，本文不公开映射。

## 来源与许可

外部四曲来自 Muldjord / El Senator（2009），依 CC BY-SA 3.0 授权，保留原包内作者声明与许可文本，仅用于本地研究，不分发原始曲包。[Debian 版权与许可](https://sources.debian.org/copyright/license/fretsonfire-songs-muldjord/2.dfsg-2.1/) · [原包](https://deb.debian.org/debian/pool/main/f/fretsonfire-songs-muldjord/fretsonfire-songs-muldjord_2.dfsg.orig.tar.gz)。Sectoid 四曲来源与 MIT 许可见[第19号](19-sectoid.md)。
