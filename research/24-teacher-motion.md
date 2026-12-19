# 24 · 声学位移与等数量盲听归档

## 范围与来源

本号归档 Sectoid 验证曲 Metal madness 的吉他单轨位移重选诊断，以及基于原路径的 12 秒五窗等数量盲听材料。位移原始汇总见 [teacher_motion.csv](data/teacher_motion.csv)，脚本见 [teacher_motion.py](teacher_motion.py)，原路径见 paths.csv（本地材料）。盲听窗口见 windows.csv（本地材料），评分模板见 ratings.csv（本地材料）。本文不读取也不公开各盲听目录中的 `key.csv` 映射。验证仅限同作者单曲，未收集真人听辨或评分结果。

## 吉他 ±50 ms 位移诊断

[teacher_motion.py](teacher_motion.py)沿用第20号在训练曲上拟合的 `frame` 与 `displaced` 权重，以及第21号在训练曲上拟合的 `teacher` 与 `muted_negative` 权重。推理只输入普通立体声混音，不使用分轨或谱面标签。主表只取 `source=guitar` 的 ±50 ms 位移行，以原混音路径选点为锚点，剔除首尾各 1 秒，只保留 `1000 ms ≤ t < 时长 - 1000 ms` 的锚点。命中容差统一为 ±15 ms。

`moved` 是重算路径落入 `t + d ± 15 ms` 的锚点数，`stationary` 是落入 `t ± 15 ms` 的锚点数，`neither` 是两处都未命中的锚点数。每个锚点分别在 `d=-50` 与 `d=+50` 两个方向各观测一次，同一锚点观测两次，分母是两次方向的观测总数，不是独立样本数。各模型原路径不同，锚点集合和分母也随之不同，不能把不同模型的分母强行统一。

表1 仅移动吉他 ±50 ms 合并，四模型在 `all` 与 `guitar_unique` 组的原始次数及分母

| 模型 | 组 | moved | stationary | neither | 分母 |
|---|---|---|---|---|---|
| frame | all | 6 | 673 | 171 | 850 |
| displaced | all | 38 | 527 | 285 | 850 |
| teacher | all | 101 | 427 | 330 | 858 |
| muted_negative | all | 176 | 298 | 388 | 862 |
| frame | guitar_unique | 0 | 41 | 27 | 68 |
| displaced | guitar_unique | 14 | 30 | 62 | 106 |
| teacher | guitar_unique | 29 | 22 | 43 | 94 |
| muted_negative | guitar_unique | 31 | 21 | 40 | 92 |

每行满足 `moved + stationary + neither = 分母`。`source=guitar` 的 `both` 计数列全部为 0。主表不混入 `source=backing` 或 `source=both` 行。

作为全局平移对照，`source=both` 的 `all` 组结果如下。两轨同移只是原混音的全局平移，不能作为分轨主导重选的证据，也不与吉他单轨结果混合。

表2 两轨同移 `source=both` 的 `all` 组校验

| 模型 | moved | stationary | neither | 分母 |
|---|---|---|---|---|
| frame | 850 | 0 | 0 | 850 |
| displaced | 850 | 0 | 0 | 850 |
| teacher | 858 | 0 | 0 | 858 |
| muted_negative | 861 | 0 | 1 | 862 |

表2 中 `muted_negative` 的唯一 `neither` 出现在 `-50 ms` 的 `other` 组，其 `guitar_unique` 组仍为 92/92 `moved`。整体平移几乎全部被计为 `moved`，说明该指标会把全局时间平移当作移动，不能据此判断模型跟随了哪条分轨。

## 从 teacher 到 muted_negative

加入纯伴奏全零负例后，全部锚点的 `moved` 从 101/858 变为 176/862，吉他独有组从 29/94 变为 31/92，`other` 组从 62/494 变为 136/642。`other` 组绝对增量远大于吉他独有组，且两套原路径的锚点集合与分母不同。邻近命中只表示重算路径落在位移或原位附近，没有匹配波形、起音身份、音高或声部，不能称为吉他识别提升，也不能当作声部准确率或真人注意力标签。

表3 三组的 `moved` 与其余去向

| 组 | teacher moved/分母 | muted_negative moved/分母 | teacher stationary/neither | muted_negative stationary/neither |
|---|---|---|---|---|
| all | 101/858 | 176/862 | 427/330 | 298/388 |
| guitar_unique | 29/94 | 31/92 | 22/43 | 21/40 |
| other | 62/494 | 136/642 | 223/209 | 211/295 |

## 12 秒五窗等数量盲听

[run_listen.py](run_listen.py)在 Metal madness 上从 0 ms 起以 50 ms 步长扫描 12 秒半开窗，筛选 `frame` 与 `teacher` 原混音路径点数相等且不少于 24 的窗口，并要求两者最后一个点击距窗口终点至少 25 ms，再按最早起点贪心选取互不重叠窗口。最终得到五窗，每窗两版点击数量相同且原路径点全部保留。A/B 只在共同原混音上叠加对应方法的点击，`original.wav` 不带点击，`guitar.wav` 与 `backing.wav` 为同增益分轨。每窗的 A/B 方法映射由系统随机源独立抽取，编号 01 至 05 只标识窗口，不能跨窗推断字母含义。映射保存在 `local/run-listen/key.csv`，本文不公开。

表4 五窗试听入口

| 片段 | 起点毫秒 | 终点毫秒 | 每版点击 | 原混音 | A | B | 吉他轨 | 伴奏轨 |
|---|---|---|---|---|---|---|---|---|
| 01 | 450 | 12450 | 46 | 原混音（本地材料） | A（本地材料） | B（本地材料） | 吉他轨（本地材料） | 伴奏轨（本地材料） |
| 02 | 18050 | 30050 | 38 | 原混音（本地材料） | A（本地材料） | B（本地材料） | 吉他轨（本地材料） | 伴奏轨（本地材料） |
| 03 | 44700 | 56700 | 46 | 原混音（本地材料） | A（本地材料） | B（本地材料） | 吉他轨（本地材料） | 伴奏轨（本地材料） |
| 04 | 100250 | 112250 | 28 | 原混音（本地材料） | A（本地材料） | B（本地材料） | 吉他轨（本地材料） | 伴奏轨（本地材料） |
| 05 | 119550 | 131550 | 39 | 原混音（本地材料） | A（本地材料） | B（本地材料） | 吉他轨（本地材料） | 伴奏轨（本地材料） |

建议流程为先听每窗的原混音，再听 A 与 B 并将偏好记录到 `local/run-listen/ratings.csv`。无差异或不确定同样必须保留并记录，不得跳过或事后删除。完成盲听评分后再试听吉他轨与伴奏轨，不要提前查看映射或让分轨改变已记录的偏好。当前 `ratings.csv` 只有表头，没有真人评分，不能据此报告偏好结果或推断注意力规律。

原路径的 `frame` 与 `teacher` 在 ±25 ms 内按一对一匹配核对时间重合，各窗重合数分别为 23/46、22/38、24/46、13/28、17/39，合计 99/197，全曲为 196/431。该重合只表示两条时间路径在容差内的邻近程度，不代表选中同一声音，也不能替代真人评判。

## 复算命令

以下命令从项目根目录运行，使用第20号所述的已有临时依赖与原包 `local/sectoid.tar.gz`。所有输出均指向尚不存在的新路径，脚本会拒绝覆盖已有目录或文件。执行顺序覆盖第20号权重、第21号教师权重与路径、本号位移汇总、等数量盲听生成，以及单点成对盲听生成。`paired_listen.py` 的输入片段目录来自 `target_listen.py` 生成的 30 至 45 秒原混音与分轨。

```powershell
$env:PYTHONPATH="$env:TEMP\auto-first-time-eval\libs;research"
py -B research/target_frames.py local/sectoid.tar.gz local/frame-validation-repeat-24
py -B research/guitar_teacher.py local/sectoid.tar.gz local/frame-validation-repeat-24/weights.npz local/guitar-teacher-repeat-24
py -B research/teacher_motion.py local/sectoid.tar.gz local/frame-validation-repeat-24/weights.npz local/guitar-teacher-repeat-24 local/teacher-motion-24-repeat.csv
py -B research/target_listen.py local/sectoid.tar.gz local/frame-validation-repeat-24/weights.npz local/frame-listen-repeat-24
py -B research/run_listen.py local/sectoid.tar.gz local/guitar-teacher-repeat-24/paths.csv local/run-listen-repeat-24
py -B research/paired_listen.py local/frame-listen-repeat-24 local/guitar-teacher-repeat-24/paths.csv local/paired-listen-repeat-24
```

本次只读核对表1至表3与 `teacher_motion.csv` 汇总一致，五窗选择与 `run_listen.select_windows` 结果一致，`research.test_teacher_motion` 与 `research.test_run_listen` 共 12 项测试通过。原归档目录 `local/run-listen`、`local/guitar-teacher` 与既有复算目录保持不动。
