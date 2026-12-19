# 22 · 分轨位移后的重选路径邻近命中诊断

## 方法与口径

[stem_motion.py](stem_motion.py)使用第20号在 Sectoid 训练曲上拟合的 `frame` 与 `displaced` 权重，对原始混音和扰动混音分别重新求解路径；`flux` 是基线。扰动只用于构造评估混音，推理仍只接收普通立体声混音，不使用分轨或谱面标签。各方法预算均为每秒 3 点、最小间距 100 ms，连续性奖励为 0；[第20号](20-target-frames.md)中 `displaced` 的训练增广是伴奏轨 ±80 ms，本诊断另做 ±50 ms 位移，两者不是同一扰动。

对每个方法、扰动源和位移 `d ∈ {-50, +50}` ms：

- 以原混音路径的选点为锚点，并只保留原路径中 `1000 ms ≤ t < 时长 - 1000 ms` 的点，剔除首尾各 1 秒。
- 在扰动混音上按相同预算重新求解路径，不沿用原选点打分。
- `stationary`：重算路径在 `t ± 15 ms` 内有选点；`moved`：在 `t + d ± 15 ms` 内有选点；`neither`：两处都没有；`both`：两处都有，是计数列而非扰动源。

CSV 的 `source` 表示被平移的分轨，`guitar` 仅移动吉他、`backing` 仅移动伴奏、`both` 同时移动两轨。主表只取外部四曲的 `source=guitar` 行：每曲先合并 `-50/+50` 两个方向的计数并除以锚点数，再对四曲等权平均。`both` 计数恒为 0，故三项百分比之和为 100%。

| 方法（仅移动 guitar，±50 ms 合并，四曲等权） | moved % | stationary % | neither % |
|---|---:|---:|---:|
| flux | 0.56 | 83.67 | 15.77 |
| frame | 3.03 | 59.00 | 37.97 |
| displaced | 14.13 | 34.47 | 51.40 |

逐曲结果（同口径，列序同主表）：

| 曲目 | frame moved | frame stationary | frame neither | displaced moved | displaced stationary | displaced neither | moved 变化 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| armygeddon | 1.52 | 64.04 | 34.43 | 8.63 | 39.34 | 52.03 | +7.11 |
| chaos_god | 1.28 | 62.84 | 35.88 | 9.38 | 40.98 | 49.64 | +8.11 |
| internal_degeneration | 4.03 | 55.67 | 40.30 | 11.79 | 35.67 | 52.54 | +7.76 |
| mutilated_mime | 5.28 | 53.46 | 41.26 | 26.73 | 21.89 | 51.38 | +21.45 |

四曲的 `moved` 和 `neither` 都上升，`stationary` 都下降；`mutilated_mime` 的 `moved` 增幅最大（5.28%→26.73%）。四曲等权后，`frame`→`displaced` 的 `moved` 从 3.03% 升至 14.13%（+11.10 个百分点），`stationary` 从 59.00% 降至 34.47%（-24.53 个百分点），`neither` 从 37.97% 升至 51.40%（+13.43 个百分点）。

## 对照、解释与限制

- **移动伴奏与反向移动吉他不是独立重复。** 把伴奏延后 `d` 与把吉他提前 `d` 所得混音只差一个全局时间平移，例如 `(guitar(t)+backing(t-d))/2` 是 `(guitar(t+d)+backing(t))/2` 的平移版本。它们不是两份独立证据；同时平移两轨也只是原混音的全局平移对照。
- **两轨一起平移。** 外部四曲 `source=both` 的等权 `moved` 比例为 flux 99.98%、frame 100%、displaced 100%；四曲中仅 armygeddon +50 ms flux 为 591/592，另有 1 个 `neither`。这说明该指标会把整体时间平移计为 `moved`，不能据此判断哪条分轨主导了重选。
- **`source=both` 不同于计数列 `both`。** 路径最小间距为 100 ms，而 `t ± 15 ms` 与 `t ± 50 ms ± 15 ms` 两窗口各取一点时最大间距仅 80 ms，小于 100 ms，故同一条重算路径不可能同时命中两窗；CSV 全部行的 `both` 计数均为 0。
- **邻近命中不等于追踪同一声音。** 锚点剔除了原路径首尾 1 秒，命中只比较重算路径与原锚点在时间和位移后的邻近程度；没有匹配波形、起音身份、音高或声部。某个 `moved` 可能是任意新选点落入位移邻窗，不能证明模型跟随了同一声音，更不能当作声部准确率或真人注意力标签。
- **与第20号严格 F1 的方向一致。** 外部四曲最高档（96）严格 F1 中，`displaced` 低于 `frame`：±25 ms 为 0.2272 对 0.2643（-0.0371），±50 ms 为 0.4561 对 0.5093（-0.0532）；`flux` 的 0.5255/0.5557 最高。伴奏错位增广没有改善跨作者严格命中，本诊断中由 `frame` 改到 `displaced` 又使未解释去向 `neither` 增加 13.43 个百分点。两者指标不同，不能互相替代。
- **范围与决策。** 外部四曲同为 Muldjord / El Senator 作者，属于事后复测，不是独立作者或独立曲目验证，也没有真人听辨。不得据此宣称泛化、证明注意力规律或把 `moved` 当作声部准确率；维持默认连续性奖励 0.15，不替换默认方法。

## 复算

从项目根目录运行；输出必须是尚不存在的新 CSV 路径（示例中如已存在请换新名），依赖第20号所述的已有临时库、原包和权重：

~~~powershell
$env:PYTHONPATH="$env:TEMP\auto-first-time-eval\libs;research"
py -B research/stem_motion.py local/sectoid.tar.gz local/muldjord.tar.gz local/frame-validation-repeat/weights.npz local/stem-motion-22-repeat.csv
~~~

脚本的参数顺序为 `sectoid external weights output`。
