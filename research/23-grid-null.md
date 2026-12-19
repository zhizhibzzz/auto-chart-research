# 23 · 网格错位零分布复核

## 目的与边界

现有[成对命中审计](paired_hits.py)用 200 次连续随机错位检查 `full` 与移除吉他和/或伴奏后的 `muted` 命中变化；本文不重算成对移除的 `kept/lost/gained`，而只回答：把零分布改成所有方法共同使用的 10 ms 网格全枚举平移后，`full` 的实际命中相对于零分布处于什么位置。输出是描述性阴性对照，不是显著性检验，也不用于调参或选择默认方案。

[grid_null.py](grid_null.py)复用[paired_hits.py](paired_hits.py)的 `load_paths`、输入常量、参考集构造，以及[guitar_teacher.py](guitar_teacher.py)的 `METHODS` 和 `references`。唯一验证曲仍为 Metal madness；两个参考组仍为 `guitar`（吉他独有点，264 点）与 `backing`（伴奏独有点，263 点），由 `flux` 的两个单轨路径相差 50 ms 以上构造，不是谱面标签或人耳注意力真值。

## 网格与计数

真实验证曲时长为 `6336251 / 44100 * 1000 = 143679.1609977... ms`，向上取整到 10 ms 为 **143680 ms**。所有方法共同枚举闭区间 `[5000, 143680 - 5000] = [5000, 138680]`、步长 10 ms 的全部 **13369** 个平移。环长和平移量都是 10 的整数倍，逐点平移及回绕后原时刻的 mod 10 余数不变（例如 `flux` 的 5 ms 余数保留，不吸附到 10 ms 帧）。

对每个方法×参考组，先验证 `full` 和参考两组时刻的排序线性相邻间隔与首尾环绕间隔均**严格大于 50 ms**；实测最小线性间隔 100 ms、最小环首尾间隔 9430 ms，全部通过。该条件保证任一 ±25 ms 闭窗内至多有一个预测点和一个参考点，从而配对差计数与朴素一对一匹配等价。随后按定稿公式计算全部参考–预测环形差：

```text
d = (ref[:, None] - full[None, :]) % length
```

展平排序后，对每个网格平移 `offset` 用 `searchsorted(..., side='left'/'right')` 统计 `[offset - 25, offset + 25]` 闭区间内 `d` 的个数。脚本对每个方法×参考组另取 7 个覆盖首尾与内部的确定性抽样平移，用[onsets.py](onsets.py)的朴素 `matches` 与[paired_hits.py](paired_hits.py)的 `circular_shift` 逐项校验；实际数据全部一致。单元测试覆盖 ±25 闭边界、刚超出边界、环绕回绕、间隔恰为 50 ms 的拒绝、mod 10 余数保持、抽样校验可发现篡改以及拒绝覆盖。

## 结果

[grid_null.csv](data/grid_null.csv)共 10 行；均值为未舍入原值的两位显示，p05/p95 按原表（均为整数）显示：

| 方法 | 分组 | 实际命中 | 偏移数 | 均值 | p05 | p95 |
|---|---|---:|---:|---:|---:|---:|
| frame | guitar | 34 | 13369 | 43.65 | 24 | 69 |
| frame | backing | 172 | 13369 | 41.92 | 7 | 106 |
| displaced | guitar | 53 | 13369 | 43.70 | 27 | 65 |
| displaced | backing | 164 | 13369 | 41.89 | 11 | 97 |
| teacher | guitar | 47 | 13369 | 43.43 | 27 | 64 |
| teacher | backing | 137 | 13369 | 42.13 | 13 | 91 |
| muted_negative | guitar | 46 | 13369 | 43.31 | 30 | 58 |
| muted_negative | backing | 64 | 13369 | 42.28 | 24 | 65 |
| flux | guitar | 33 | 13369 | 43.59 | 25 | 69 |
| flux | backing | 224 | 13369 | 42.53 | 5 | 109 |

10 行的 `method/reference_group` 与 `hits` 均与[paired_hits.csv](data/paired_hits.csv)的 `full` 列一致。

## 与成对移除及 200 次连续错位的对比

[paired_hits.py](paired_hits.py)同时做两件事：按参考索引集合比较 `full` 与移除声部后的 `muted`（成对移除的 `kept/lost/gained`），并抽取 **200 次**连续均匀随机平移（种子 `20261218`，范围 5000 到 `length - 5000`，所有方法共用）。本文保留 `full` 的实际命中，仅把零分布换成 **13369 个**确定性 10 ms 网格平移。因此本文与现有成对命中审计的零分布**同时改变了抽样方式（200 个随机点 → 全网格点）和周期/频率结构（连续平移 → 10 ms 周期网格）**，两组结果不能视为同一零分布的重复抽样，也不能据此构造 p 值或作显著性检验；13369 个相邻平移高度相关，不是 13369 个独立样本。

`teacher` 吉他实际命中 47：旧 200 次连续错位均值 39.89（区间 23.95–57），本次网格错位均值 43.43（区间 27–64）。五种方法的吉他实际命中均同时落在旧连续区间和本网格区间内：

| 方法 | 吉他实际命中 | 旧连续 p05–p95 | 网格 p05–p95 |
|---|---:|---:|---:|
| frame | 34 | 22.00–64.05 | 24–69 |
| displaced | 53 | 24–61 | 27–65 |
| teacher | 47 | 23.95–57 | 27–64 |
| muted_negative | 46 | 26–53 | 30–58 |
| flux | 33 | 21.95–60.10 | 25–69 |

伴奏 `muted_negative` 的实际命中 64，高于旧连续零分布 p95 62.05，但低于本次网格 p95 65，且落在网格区间 24–65 内；旧均值 40.405、网格均值 42.28。这只能说明它位于旧 200 次抽样的高分位附近、同时落在网格分布的上部，**不能断言显著高于机会水平**：零分布定义已经改变，分位数也不是检验 p 值，且同时检查了多方法、多分组。

## 失败案例与解释边界

- **flux 移除吉他后为 0 是构造结果**。`guitar` 参考集定义为 `flux/no_backing` 中距所有 `flux/no_guitar` 点均大于 50 ms 的独有点，而移吉他的 `muted` 输入正是 `flux/no_guitar`；因此其 ±25 ms 命中必为 0，与数据无关，不能作为独立的阴性对照证据。`backing` 组的 0 同理（伴奏独有点来自 `flux/no_guitar`，移除伴奏输入为 `flux/no_backing`）。
- **旧 p95 越界并不稳固**。`muted_negative/backing` 的 64 从旧 p95 62.05 之外变为网格 p95 65 之内，正是不能把单次分位越界解读为显著性的反例；改变零分布抽样与周期后，尾部分位本身发生移动。
- **方法适用条件有限**。本文只适用于线性及环绕间隔均严格大于 50 ms 的稀疏点集；脚本遇到 ≤50 ms 会直接报错，不会静默用配对差计数冒充一对一匹配。仅一条验证曲的一份谱、参考是单轨 flux 代理而非听觉或谱面真值，不得用测试集调参；不做提交或发布。
- **其他风险**。环长由真实时长向上取整 0.839 ms 得到，5000 ms 边界余量避免平移窗跨越时间轴端点，但仍属人工环形零模型；未收集真人听辨。

## 复算与验证

从项目根目录运行，使用已有临时库环境。脚本拒绝覆盖已有输出；复算整表请输出到尚不存在的新路径，例如 `local/grid-null-repeat.csv`。

```powershell
$env:PYTHONPATH="$env:TEMP\auto-first-time-eval\libs;research"
py -B -m unittest -v research/test_grid_null.py
py -B -m unittest discover -s research
py -B research/reproduce.py
# 首次生成 research/data/grid_null.csv（文件已存在时会拒绝覆盖）
py -B research/grid_null.py local/sectoid.tar.gz local/guitar-teacher/paths.csv research/data/grid_null.csv
# 已有结果时复算到新路径
py -B research/grid_null.py local/sectoid.tar.gz local/guitar-teacher/paths.csv local/grid-null-repeat.csv
```

当前运行：新增专项单测 17 项通过，全量单测 232 项通过，`reproduce.py` 快照检查通过；实际 CLI 生成 10 行表，抽样平移朴素匹配校验全部通过。数据与监督边界沿用[第20号](20-target-frames.md)及现有成对命中审计，不改变既有模型、默认连续性奖励或研究结论。
