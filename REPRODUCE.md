# 复现指南

[返回首页](README.md)

## 环境

以下命令从仓库根目录运行。建议使用独立虚拟环境。示例以 Python 3.11 及以上为目标，发布前测试环境为 Windows 和 Python 3.14。安装阶段需要获取依赖，以下公开示例运行时无需联网。

```bash
python -m venv .venv
```

Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1`，macOS 或 Linux 使用 `source .venv/bin/activate`。然后执行 `python -m pip install -r requirements.txt`。若系统将 Python 3 命名为 `python3` 或 `py`，请相应调整创建环境的命令。

## 1. 检查派生统计

```bash
python -B research/reproduce.py
```

这一步只用标准库。程序从已收录的 CSV 检查社区记录、First Time 分段与难度对照，以及 BMS 汇总。正常结束会显示 `OK - community, sections, pairs, corpus`。它不能代替读取原谱重新计算。自行准备相应版本的原始材料后，可用 `--help` 查看从原始输入复算和指定独立输出目录的选项。[数据来源与筛选](research/02-evidence.md)

## 2. 运行双声部实验

```bash
python -B duet_demo.py
python -B duet_demo.py --full
```

第一条命令只运行一组。第二条命令运行 60 组，每组由交叉和折返两种走向、三种音色条件组成。两条旋律相遇后，它们应当继续前进，还是转向折返？在 bridge 条件下，供评分的短片段相同，前后文提供了区分两种走向的线索。clear 保留清晰的音色线索，blind 则让配对的完整波形也相同。

N 使用局部双音选择和音色记忆。dp_all 对整段候选路径做离线优化，可以使用未来信息。程序输出三列分数，按评分音和基础组等权计算。

| 列 | 含义 |
| --- | --- |
| paired | 在同一相对帧，交叉与折返两种走向的双音和身份都正确 |
| ordered | 单个案例两个音高及各自声部身份均正确 |
| unordered | 两个音高均正确，忽略身份 |

本次全量运行的 bridge 参考值如下。

| 方法 | paired | ordered | unordered |
| --- | ---: | ---: | ---: |
| N | 0 | 1/2 | 1 |
| dp_all | 89/360 | 449/720 | 239/240 |

路径优化改善了身份双对率，也引入了少量音高选择错误。第 128 号研究要求无序双音正确率不下降，整体判据未通过。示例仅复现探针指标，不包含原实验的全部审计和评分。相同波形的不同标注不能计作独立录音。[后续前视实验](experiments/context-ablation-129/report.md)

## 3. 从音乐生成三档时间骨架

```bash
python -B experiments/nested-skeleton-141/skeleton.py input.wav output-demo
```

输入为至少两秒、16–96 kHz、非静音的双声道文件。建议先用较短的 WAV 文件，程序将整段音频读入内存。输出写入新目录，已有目录会触发错误。

- `onsets.csv` 每行一个候选点。时间单位为毫秒。每档的 1 表示入选，0 表示未入选。以 `nested_` 开头的列强制低档为高档子集，以 `independent_` 开头的列给出各档单独优化的对照。
- `summary.json` 记录输入摘要、周期估计、候选数量、预算、实际选点数及最小间距。

| 档位 | 全曲预算上限 | 相邻间距下限 |
| --- | ---: | ---: |
| light | 平均每秒 2 点 | 180 ms |
| standard | 平均每秒 3 点 | 100 ms |
| dense | 平均每秒 5 点 | 60 ms |

预算按总时长计算并向下取整。算法可以少选。候选分数用于当前算法内的相对排序，不能解释为玩家会听到该声音的概率。

## 4. 自动检查

```bash
python -B -m unittest discover -s research
python -B check_experiments.py
python -B experiments/voice-following-phase-one/check.py
```

基础测试在干净的公开环境中会跳过依赖私有材料的项目。如果系统临时目录中已有 `auto-first-time-eval/source.zip`，三项历史复算会尝试读取 `local/voices.npz`，其中两项还依赖第 34 号实验的 `local/mix-choice-34/raw` 基线。材料不齐会导致失败。只检查公开材料时，请给测试进程指定独立的空临时目录（Windows 下设置 TEMP 与 TMP），保留原实验文件。

实验检查按目录创建独立进程，先验证各方案的 SHA-256。第 132、133、134 号在导入时需要第 131 号私有冻结文件，缺少时整组跳过。请保留 Git 中受校验文件的原始换行格式。

第三条命令单独检查[声部连续跟随第一阶段](experiments/voice-following-phase-one/)的 96 行匿名统计，输出两档容差和两条基线的差值。它不读取音频、加载权重或重训模型。

<a id="scope"></a>
## 复现边界

- 本仓库是研究项目的公开快照。研究编号沿用原始记录，编号之间有空缺。历史报告中出现的 `local/`、`run1/`、临时目录及命令描述原实验环境。公开脚本和部分结果分别整理在 `experiments/` 及各研究的 `results/` 内。
- 历史实验保留原材料哈希检查。部分程序需要本地原包、权重、逐帧表或上游实验的完整冻结输出。单元测试通过只表明相应代码路径通过检查。公开快照无法独立重建每一项历史结果。
- 社区记录只保留索引字段和来源链接。其他 CSV 包括派生统计、误差分析及少量案例。原曲、独立分轨、谱面文件和真人试听材料均未附带。请自行确认使用权限，勿提交原始材料或含本机信息的日志。
- 数据来源和实验条件可查阅 [BMS](research/02-evidence.md)、[独立鼓演奏](research/06-groove.md)、[舞步曲](research/17-sm5.md) 和 [吉他曲](research/19-sectoid.md)。比较模型时，同作品的不同难度、分轨和派生混音必须归入同一组，避免泄漏。
