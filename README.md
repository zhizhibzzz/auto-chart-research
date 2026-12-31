# Auto Chart Research · 自动制谱研究

从普通立体声混音出发，研究音乐游戏谱面应该**何时落音、跟随哪个声部、降低难度时保留什么**。

Research on rhythm-game chart generation from stereo mixes. Includes a three-density onset selector, synthetic voice-tracking experiments and reproducible evaluation tools.

[项目阶段评估：已验证能力、失败证据和下一步](PROJECT-STATUS.md)

**2026-12-31 研究更新** · [声部连续跟随第一阶段](experiments/voice-following-phase-one/)比较暂缓连接到期后的三种路径选择策略，附匿名逐作品计数和复核脚本。第 21 轮未通过验收，固定连续性奖励仍为 0.15。

想导入音频、编辑和试玩谱面，可下载独立项目[拾音 Shiyin](https://github.com/zhizhibzzz/shiyin/releases/latest)。它使用浏览器内的检测器，研究数据与评估分数不适用于便携版。

在 [101 份 BMS 的统计](research/02-evidence.md)中，54,427 个可打时刻里有 32,671 个同时出现背景声。即使知道按键时间，也很难判断玩家正在演奏哪个声音。这个项目把起音检测、声部跟随和采音选择分开检验。

## 试用

建议使用 Python 3.11 或更新版本，在虚拟环境中运行。安装和结果解读见[复现指南](REPRODUCE.md)。

```bash
git clone https://github.com/zhizhibzzz/auto-chart-research.git
cd auto-chart-research
python -m pip install -r requirements.txt
python duet_demo.py
```

**没有音频时**，上面的示例会在内存中合成两条旋律。观察它们汇合后交叉或折返时，跟踪器能否分清原来的声部。加上 `--full` 可运行全部 360 个合成案例。

**使用自己的音乐时**，准备一段有权使用的立体声 WAV 文件，运行以下命令。输出目录必须尚未存在。

```bash
python experiments/nested-skeleton-141/skeleton.py input.wav output-demo
```

打开 `output-demo/onsets.csv`，筛选 `nested_standard=1`，按 `onset_ms` 读取标准档的落音时间。轻量档的点全部包含在标准档里，标准档的点全部包含在密集档里。详情见 [141 号算法](experiments/nested-skeleton-141/report.md)。

本仓库的研究工具输出候选时间和三档选点。完整排键与试玩由独立客户端提供，尚未通过真人实验确认可玩性或谱师意图。

## 从哪里读起

| 问题 | 研究与证据 |
| --- | --- |
| 哪些声音可以成为演奏对象？ | [音乐理解设计](research/01-engine.md) · [混音声部](research/05-voices.md) · [独立鼓演奏](research/06-groove.md) |
| 两条旋律汇合后还能认出来吗？ | [合成示例](duet_demo.py) · [前视长度与声部归属](experiments/context-ablation-129/report.md) |
| 降难度时保留哪些音？ | [难度取舍](research/12-difficulty.md) · [不同鼓难度](research/41-drum-retention.md) · [动机与保留](experiments/masked-phrase-131/report.md) |
| 选对时间后，声音角色能跟着变吗？ | [声部选择](research/29-choice-conflicts.md) · [角色反转](experiments/family-reversal-144/report.md) · [单独出现的起音](experiments/exposed-voice-145/report.md) |

## 哪些方法还不够好

- [142 号](experiments/natural-skeleton-142/report.md)在三首已见作品上，嵌套选点的 ±25 ms 时间 F1 为 0.4737，纯频谱基线为 0.5459。跨难度一致性没有带来更好的时间匹配。
- [145 号](experiments/exposed-voice-145/report.md)在已知检测与声音类别对应关系的条件下，利用附近单独出现的声音推断角色。去重后，角色反转的两个时刻都严格选对的比例仅为 4.53%。这个诊断还依赖额外标注。

合成双奏、已见歌曲复测和跨作品验证分别报告。保留失败结果和对照，固定连续性奖励 0.15 仍为原研究默认值。

## 仓库范围与许可

[research](research/) 包含基础代码、测试、研究笔记和派生统计。[experiments](experiments/) 收录部分追踪器、第 129–145 号阶段研究与声部连续跟随的阶段统计。公开版按可分发范围整理，部分历史实验依赖本地材料，详见[复现边界](REPRODUCE.md#scope)。

项目自有代码和文档采用 [MIT 许可证](LICENSE)。第三方作品和数据的权利归各自权利人所有。本仓库不分发原始曲包、录音、谱面、训练权重或本地留出集。
