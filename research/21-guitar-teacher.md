# 21 · 吉他教师监督与负例消融

## 依赖与范围
本号依赖[第20号](20-target-frames.md)的10 ms音频帧特征、flux频谱峰候选、路径求解器与±25/±50 ms匹配口径，沿用每秒3点预算、100 ms最小间距与时间连续性奖励0。[guitar_teacher.py](guitar_teacher.py)在普通立体声混音上训练吉他起音教师并生成五种方法路径。本号回答的问题是，给教师加入纯伴奏全零标签负例后，混音输入上的吉他参考命中是否提高，伴奏参考命中与两组外点如何变化。

## 原理与监督边界
教师监督只来自训练两曲的分轨。训练固定为Sectoid的Escape from chaosland与Feelings，`train()`对每曲读取吉他轨与伴奏轨，构造原混音`(guitar+backing)*.5`的帧特征`x_full`，用吉他单轨`flux(guitar, rate)`在每个10 ms帧中心±15 ms窗口取最大频谱峰，经过`log1p(峰/中位数)`变换得到连续目标`y`。`teacher`只用`stats(x_full, y)`拟合回归。`muted_negative`在相同`stats(x_full, y)`之外，再加入纯伴奏输入`features(backing*.5)`的样本并全部标为0，拟合同一个回归器。两者推理时都读取普通混音`full`，不输入分轨或谱面标签，因此“压低伴奏”指训练时加入纯伴奏负例约束，不是推理时衰减伴奏轨。训练不使用Metal madness。Metal madness为同作者单曲验证，不参与训练、标准化或调参。

两套参考集由单轨flux路径重建。脚本从归档路径表（本地材料）取`flux`在`no_backing`（吉他单轨）与`no_guitar`（伴奏单轨）输入上的路径，保留与另一单轨路径所有点距离都严格大于50 ms的点。得到吉他独有参考264点与伴奏独有参考263点。它们只是两条单轨信号检测路径的差集代理，不是谱面标签，也不是声部或听觉注意真值。

## 五种方法的验证结果
下表数据来自原始结果[guitar_teacher.csv](data/guitar_teacher.csv)。参考命中均为±25 ms按参考点计一次，谱面命中为Metal madness最高档96的参照时刻，其余点为431个选点中既不命中吉他参考也不命中伴奏参考的点，按`431 - 吉他命中 - 伴奏命中`得到。两套参考点相距均大于50 ms，±25 ms容差区间不重叠，因此两类命中互斥。

表1 混音输入`full`的五种方法

| 方法 | 吉他参考 | 伴奏参考 | 其余点 | 谱面±25 | 谱面±50 |
|---|---|---|---|---|---|
| frame | 34 | 172 | 225 | 223 | 248 |
| displaced | 53 | 164 | 214 | 187 | 229 |
| teacher | 47 | 137 | 247 | 42 | 239 |
| muted_negative | 46 | 64 | 321 | 42 | 179 |
| flux | 33 | 224 | 174 | 19 | 243 |

表2 移除吉他输入`no_guitar`的对照，参考集与谱面口径同表1，`retained25`为重选路径与该方法混音原选点±25 ms的重合数。

| 方法 | 吉他参考 | 伴奏参考 | 其余点 | 谱面±25 | 谱面±50 | retained25 |
|---|---|---|---|---|---|---|
| frame | 29 | 188 | 214 | 225 | 241 | 360 |
| displaced | 35 | 201 | 195 | 200 | 223 | 304 |
| teacher | 19 | 184 | 228 | 16 | 207 | 273 |
| muted_negative | 40 | 99 | 292 | 25 | 149 | 179 |
| flux | 0 | 263 | 168 | 9 | 238 | 359 |

## 负例消融复算
[negative_audit.py](negative_audit.py)用标准库从`paths.csv`重建两套独有参考集，按参考索引比较混音输入`teacher`与`muted_negative`在±25 ms内是否命中。保留为加负例前后都命中的参考点，丢失为仅加负例前命中，新增为仅加负例后命中。脚本同时验证各路径均431点、相邻点最小间距不小于100 ms、点不重复、两参考集最小跨距大于50 ms且任一选点不会同时命中两套参考。实际结果与[negative_audit.csv](data/negative_audit.csv)一致。

| 组 | 参考总数 | teacher命中 | muted_negative命中 | 保留 | 丢失 | 新增 |
|---|---|---|---|---|---|---|
| 吉他独有 | 264 | 47 | 46 | 24 | 23 | 22 |
| 伴奏独有 | 263 | 137 | 64 | 43 | 94 | 21 |
| 两组外 | — | 247 | 321 | — | — | — |

两组恒等式为`47 = 24 + 23`、`46 = 24 + 22`、`137 = 43 + 94`、`64 = 43 + 21`，两组外点为`431 - 47 - 137 = 247`与`431 - 46 - 64 = 321`。

## 结论与边界
teacher加纯伴奏负例后，混音吉他参考命中从47变为46，没有提高，伴奏参考命中从137降到64，两组外点从247升到321。谱面±25命中保持42，谱面±50命中从239降到179。该消融压低了伴奏参考命中，但没有带来吉他命中的提升。

不可把两组外点定为错误或负例。两套参考集只是单轨flux路径的差集代理，两组外点可能对应谱面时刻、其他吉他或伴奏起音，也可能来自单轨检测与混音检测的差异，本实验没有逐点真值来判定。也不可作逐点因果解释。加入负例改变整个回归器的分数，路径再在预算、100 ms最小间距与连续性奖励0下整体重选，表中的保留、丢失、新增是集合层面的差异，不是对单个点做移除伴奏的反事实测试。验证仅限同作者单曲Metal madness，不是多作者泛化证据，且未收集真人听辨结果。

## 复算、原始输出与归档
生成当前审计归档的命令如下，输出目标必须尚不存在，脚本拒绝覆盖。

```powershell
py -B research/negative_audit.py local/guitar-teacher/paths.csv research/data/negative_audit.csv
```

复算至新路径时请换一个尚不存在的文件名，父目录需已存在。

```powershell
py -B research/negative_audit.py local/guitar-teacher/paths.csv local/negative-audit-repeat.csv
```

原始实验输出与归档保持不动，包括归档路径表（本地材料）、[原始汇总表](data/guitar_teacher.csv)以及本次新增的[negative_audit.csv](data/negative_audit.csv)。脚本[negative_audit.py](negative_audit.py)只读输入路径表，输出采用带BOM的UTF-8 CSV，含两行参考组和`group,reference_total,teacher_hits,muted_hits,retained,lost,added,teacher_outside_both,muted_outside_both`九列。

## 单点试听与局限
[paired_listen.py](paired_listen.py)读取同一份路径表，重建吉他独有参考后限制在31至44秒。它逐个参考点挑选`frame`与`teacher`混音命中、各自移除吉他输入未命中且另一方法混音未命中的点，点击放在该方法混音路径最近预测时刻，将两种方法随机排成A、B两个30至45秒片段。点击对应单点参考候选，不是整谱或声部真值。local/paired-listen（本地材料）已归档original.wav（本地材料）、guitar.wav（本地材料）、backing.wav（本地材料）、A.wav（本地材料）、B.wav（本地材料）、License.txt（本地材料）与映射文件key.csv（本地材料）。本文不公开A、B对应的方法映射。当前ratings.csv（本地材料）只有表头，未收集真人评分或备注。试听仅覆盖单曲15秒片段与frame、teacher两种方法，未包含muted_negative，不能直接比较负例消融的听感差异，也不能据此推断注意力规律。
