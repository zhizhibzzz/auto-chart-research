# 从混音选择演奏时刻与声部

[首页](../README.md) · [程序](pick_audio.py) · [九谱对照](data/picks.csv) · 普通试听（本地材料） · 留白试听（本地材料）

## 如何使用

安装 NumPy、SciPy 和 SoundFile，使用[七类检测模型](05-voices.md)。以下命令在项目根目录运行。可替换为自己的单声道或立体声文件。程序离线读取整段，动态规划的回溯表随候选数与预算的乘积增长，建议先测短片段。

```powershell
py -B research/pick_audio.py local/sections/tail.wav local/voices.npz local/tail-picks.csv --density 3 --preview local/tail-clicks.wav
py -B research/pick_audio.py local/sections/tail.wav local/voices.npz local/tail-rest.csv --density 3 --rest 3429 17143 --preview local/tail-rest.wav
```

试听中的短提示音标出入选时刻，音乐本身保留。提示音不表示检测到了哪件乐器。查看 普通版 CSV（本地材料） 或 留白版 CSV（本地材料），筛选 selection 等于 1 查看入选声部。输入没有键位或难度标签，输出也不安排键位。

- onset_ms 从音频开头计时。family 是模型预测的采样族。stream_id 和 run_length 来自在 500 ms 内相连的同类检测。alternatives 列出前后 25 ms 的其他候选。
- score 是检测器原分数，strength 是 log(1 + 分数 / 本类检测阈值)。两者都不是听者关注概率。evidence 的 rest 表示落在指定留白内，spacing 表示离入选点不足 60 ms，budget 表示其他未入选项。continuation 标记得到延续奖励的入选项，不能说明该奖励单独改变了决定。
- 每次只选一个声部。默认平均每秒 3 次，按可用时长乘目标密度向下取整。--rest 可重复，按毫秒给出含起点、不含终点的区间。先合并重叠区间并裁剪到音频范围，再从预算中扣除。暂停选点不会暂停音乐。示例的留白由人工指定，未保留原谱的两次效果音。
- 动态规划先在间隔约束下尽量填满预算，再最大化分数总和。--mode raw 用原分，relative 用 strength，默认 context 在 relative 基础上为相邻入选同族且间隔不超过 500 ms 的每一对加 0.15。该奖励是人为设定的实验参数。路径一次考虑全曲，允许使用未来信息。

## 同一混音能决定多少

使用 DJ AE 的 [First Time 原包](02-evidence.md)，#001–056 共 96 秒，原始 voices.npz 见过同一套采样。检测和选择只接收混音、模型、密度与模式。按事件签名复用三组音频的预测。全部九谱 × 三个密度 × 三种策略共 81 行。无人工留白。以下均为默认每秒三次，共 288 个入选点。

| 7K 参考谱 | 只按时间命中，context | 时间和采样族都命中，raw | 同时命中，relative | 同时命中，context |
|---|---:|---:|---:|---:|
| N | 243 | 173 | 170 | 181 |
| H | 263 | 202 | 201 | 205 |
| A | 210 | 199 | 222 | 210 |

每个入选点匹配最近的 ±25 ms 有键时刻，等距时取较早时刻。入选间隔至少 60 ms，所以不会重复使用参考。和弦只需命中一个可打采样族。未覆盖的声音照计失误。七类至少覆盖 N、H、A 中的 396/432、460/493、591/673 个有键时刻。single_trials 为时间命中且只有一个可打事件的子集。alternatives_hit 要求入选点或其备选在参考前后 25 ms 内包含可打族。

7K N 的 243 次时间命中中，229 次在候选里包含参考声部，最终选对 181 次。这 48 次差距值得优先检查声部排序。7K A 在 210 个时间命中处都选中了可打声部，却另有 78 个入选点落到尾奏，全部与谱面不符。对同一尾奏的 5K A、14K A，78 个点都符合谱面。留白意图无法从这个音频对照唯一确定。也没有理由把 context 当作全部难度上的最优策略。

```powershell
py -B research/pick_study.py "D:\BMS\first_time.zip" local/voices.npz local/picks-check.csv
py -B -m unittest discover -s research
```
