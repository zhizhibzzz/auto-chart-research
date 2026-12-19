# 39 · 冻结四模型迁移到既有 Groove 六段与叠加混音

[返回首页](../README.md) · [06 Groove 历史评估](06-groove.md) · [36 配对训练](36-paired-voice-fit.md) · [38 五宽度单模型](38-width-voice-fit.md) · [复算脚本](groove_transfer.py) · [专项测试](test_groove_transfer.py) · [主快照](data/groove_transfer.csv) · 本地明细、模型与日志（本地材料）

本页只读测试四个已冻结的 First Time 模型（05 `orig`、36 `mono36`/`joint36`、38 `multi38`）在 06 号既有 Groove 六段纯鼓录音及其叠加混音上的迁移、误报与失败例。**不训练、不调参、不校准阈值、不改变默认、不调用 `groove_eval.evaluate`、不加载 06 号 `joint`/`mixed` 模型。** 六个测试段与 06 号相同，叠加混音使用同一 First Time 原包采样音色（已见）；因此这是已见六段的探索性复测，**不是独立验证**，不能外推到新作品、未见音色或真人注意力。

## 1. 冻结模型、输入与判定口径

- **基线与环境**：`TEMP/auto-first-time-eval/source.zip` SHA-256 `1c7fe9af...2b4c8349`；`groove_data.verify` 按 `groove_sources.csv` 核验 12 个 Groove 训练/测试文件的 SHA-256 及 `info.csv`（`3e17eef2...4e6b11b`）；06 号快照 `research/data/groove_eval.csv` SHA-256 `9cb5fee9...462c91f`。模型文件计算前后重新核验，四个文件字节均未变化（见 `raw/models.csv`）。
- **冻结模型**：四个模型均为 44,506 字节，数组仅 `names/center/bias/weights/thresholds`；`joint36` 是 36 号只用合成种子 11–14 的配对联合模型，**不是** 06 号用真实 Groove 训练段拟合的 `joint`。

| ID | 来源/角色 | 本地文件 | SHA-256 | 训练来源（与 06 joint/mixed 不同） |
|---|---|---|---|---|
| `orig` | 05 原模型 | voices.npz（本地材料） | `4ea3b7dae1b32e1ae1a974576d4c954f58089becd59a88010a778fb21a847ace` | 05 合成样本组合 |
| `mono36` | 36 单声道专用 | mono.npz（本地材料） | `6ac0bc5ec375eac708e18c2614b209d4cb521f90812665143dd32e14a68f88b5` | 36 合成种子 11–14 下混，λ10 |
| `joint36` | 36 配对联合 | joint.npz（本地材料） | `b2f71794db9556dd2898f66edbfdbb174a8d0e71fff5f248658e94c305f9ac26` | 36 合成种子 11–14 原声+下混等权，λ20 |
| `multi38` | 38 五宽度单模型 | multi.npz（本地材料） | `4dbab3c8d242ca9863ebc88b6fb1792207b9bc4fb2d04cc8957966120df2931c` | 38 合成种子 11–14 五宽度等权，λ50 |

- **严格复用 06**：只调用 `groove_eval.verify`、`recording`、`overlay`、`score` 及 `listening.load_archive`，测试段顺序等于 `groove_data.TEST`，原 bar 映射固定为 `(1, 9, 25, 33, 41, 49)`，叠加取 `charts['7KA']` 八小节旋律层并由 `groove_eval.overlay` 生成。四个模型一次传给 `score`，未另写检测/匹配器。
- **输入与声道审计**（12 行见 `raw/channels.csv`（本地材料））：
  - `original` 保持文件中实际声道；`mono` 为左右声道算术均值复制到两个声道（float64）。纯鼓与叠加两种材料分别做这两输入，共 24 组 PCM 评估。
  - `drummer3/session1/11` 与 `drummer9/session1/7` 原始纯鼓为 **1 声道**（1,058,400 帧、24.0 s）：`original` 保留单声道，`mono` 复制为双声道相同信号，均标 `source_mono=1`、`downmix_degenerate=1`。
  - 另外四段纯鼓为立体声，声道不同样本数/总帧数及最大绝对差：`drummer1/eval_session/1` 1,224,653/1,227,131、0.185059；`drummer5/eval_session/7` 1,168,652/1,227,131、0.133759；`drummer7/eval_session/1` 1,225,813/1,227,130、0.286469；`drummer8/eval_session/7` 1,213,967/1,227,131、0.208099。
  - 六段叠加混音均为 2 声道、604,800 帧（13.714286 s），`downmix_degenerate=0`；除 `overlay/drummer7/eval_session/1` 有 604,757 个声道不同样本外，其余 5 段均为 604,800/604,800；最大绝对差范围 0.027112–0.273692。
- **网格闭合与原始基线**：6 段 × 2 材料 × 2 输入 × 4 模型 × 7 族 × 2 容差 = **1,344 行**，主容差 ±25 ms、辅 ±50 ms；逐行保存 `reference/predicted/hits/false_positive/f1`。`orig` 在 `original` 输入上的 168 行（12 轨×7 族×2 容差）与 06 快照 `frozen` 逐字段完全一致（`raw/baseline_alignment.csv` 168/168 `match=1`），覆盖纯鼓与叠加。

## 2. 结果

### 2.1 纯鼓四类微 F1 与非鼓输出数

四类微 F1 只合并 `kick/snare/oh/ch` 的参考与预测（分母为所选族 `reference+predicted`）；`bass/piano/lead` 在纯鼓上的输出不计入四类分母，单独记“非鼓输出数”（两容差下同一计数独立于匹配）。完整计数见 `raw/summary.csv`（本地材料）、`raw/nondrum_outputs.csv`（本地材料）。

| 容差 | 模型 | 输入 | ref | pred | hits | FP | FN | 四类微 F1 | 非鼓输出 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 25 | orig | original | 1096 | 729 | 447 | 282 | 649 | 0.4899 | 555 |
| 25 | orig | mono | 1096 | 558 | 354 | 204 | 742 | 0.4281 | 457 |
| 25 | mono36 | original | 1096 | 732 | 385 | 347 | 711 | 0.4212 | 1135 |
| 25 | mono36 | mono | 1096 | 735 | 387 | 348 | 709 | 0.4227 | 1137 |
| 25 | joint36 | original | 1096 | 737 | 398 | 339 | 698 | 0.4343 | 1021 |
| 25 | joint36 | mono | 1096 | 647 | 359 | 288 | 737 | 0.4119 | 975 |
| 25 | multi38 | original | 1096 | 579 | 369 | 210 | 727 | 0.4406 | 816 |
| 25 | multi38 | mono | 1096 | 364 | 267 | 97 | 829 | 0.3658 | 700 |
| 50 | orig | original | 1096 | 729 | 467 | 262 | 629 | 0.5118 | 555 |
| 50 | orig | mono | 1096 | 558 | 356 | 202 | 740 | 0.4305 | 457 |
| 50 | mono36 | original | 1096 | 732 | 403 | 329 | 693 | 0.4409 | 1135 |
| 50 | mono36 | mono | 1096 | 735 | 405 | 330 | 691 | 0.4424 | 1137 |
| 50 | joint36 | original | 1096 | 737 | 419 | 318 | 677 | 0.4572 | 1021 |
| 50 | joint36 | mono | 1096 | 647 | 372 | 275 | 724 | 0.4269 | 975 |
| 50 | multi38 | original | 1096 | 579 | 383 | 196 | 713 | 0.4573 | 816 |
| 50 | multi38 | mono | 1096 | 364 | 272 | 92 | 824 | 0.3726 | 700 |

- 纯鼓上三套新模型的原声输入四类 F1（0.4212–0.4406@25）都低于冻结 `orig` 0.4899，且 `mono` 下混输入也未超过 `orig` 原声基线；`orig` 自己对下混从 0.4899 降到 0.4281。非鼓误报方面，`multi38` 816/700 最低，`orig` 555/457，`mono36` 1135/1137 与 `joint36` 1021/975 更高。
- 原始 `orig`·`original` 的 ±25/±50 结果精确复原 06 冻结行（包括四类 F1 0.4899/0.5118、非鼓输出 555、叠加七类 F1 0.6230/0.6461）。

### 2.2 叠加七类及其中四鼓/三旋律微 P/R/F1

六段叠加混音合计有 1,252 个参考起音，其中四类鼓声 544 个，三类旋律 708 个。旋律全部来自 7KA 旋律层。七类 `all7`、四鼓 `drums4`、三旋律 `tonal3` 分别按族计数合并计算微 P/R/F1，三个 scope 的 `reference/predicted/hits` 逐行满足 `all7 = drums4 + tonal3`。

纯鼓使用完整录音，叠加条件只用各段开头的 8 小节长度（13.714286 秒）。两者的鼓声参考分母不同，不能直接用两组 F1 的差值估算添加旋律造成的损失。

**±25 ms（主）**

| 模型 | 输入 | all7 P | all7 R | all7 F1 | drums4 P | drums4 R | drums4 F1 | tonal3 P | tonal3 R | tonal3 F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| orig | original | 0.7364 | 0.5399 | 0.6230 | 0.2200 | 0.0809 | 0.1183 | 0.8802 | 0.8927 | 0.8864 |
| orig | mono | 0.4662 | 0.2204 | 0.2993 | 0.2549 | 0.0956 | 0.1390 | 0.5773 | 0.3164 | 0.4088 |
| mono36 | original | 0.6223 | 0.5304 | 0.5727 | 0.2222 | 0.0441 | 0.0736 | 0.6674 | 0.9040 | 0.7678 |
| mono36 | mono | 0.6215 | 0.5312 | 0.5728 | 0.2202 | 0.0441 | 0.0735 | 0.6670 | 0.9054 | 0.7681 |
| joint36 | original | 0.6398 | 0.5575 | 0.5958 | 0.1667 | 0.0717 | 0.1003 | 0.7690 | 0.9308 | 0.8422 |
| joint36 | mono | 0.6795 | 0.4808 | 0.5631 | 0.2750 | 0.0404 | 0.0705 | 0.7196 | 0.8192 | 0.7662 |
| multi38 | original | 0.7333 | 0.5447 | 0.6251 | 0.2276 | 0.0607 | 0.0958 | 0.8268 | 0.9167 | 0.8694 |
| multi38 | mono | 0.7082 | 0.3179 | 0.4388 | 0.4103 | 0.0294 | 0.0549 | 0.7304 | 0.5395 | 0.6206 |

**±50 ms（辅）**

| 模型 | 输入 | all7 P | all7 R | all7 F1 | drums4 P | drums4 R | drums4 F1 | tonal3 P | tonal3 R | tonal3 F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| orig | original | 0.7636 | 0.5599 | 0.6461 | 0.3050 | 0.1121 | 0.1640 | 0.8914 | 0.9040 | 0.8976 |
| orig | mono | 0.5372 | 0.2540 | 0.3449 | 0.3676 | 0.1379 | 0.2005 | 0.6263 | 0.3432 | 0.4434 |
| mono36 | original | 0.6532 | 0.5567 | 0.6011 | 0.3611 | 0.0717 | 0.1196 | 0.6861 | 0.9294 | 0.7894 |
| mono36 | mono | 0.6523 | 0.5575 | 0.6012 | 0.3578 | 0.0717 | 0.1194 | 0.6857 | 0.9308 | 0.7897 |
| joint36 | original | 0.6746 | 0.5879 | 0.6283 | 0.2692 | 0.1158 | 0.1620 | 0.7853 | 0.9506 | 0.8601 |
| joint36 | mono | 0.7156 | 0.5064 | 0.5931 | 0.4250 | 0.0625 | 0.1090 | 0.7444 | 0.8475 | 0.7926 |
| multi38 | original | 0.7634 | 0.5671 | 0.6508 | 0.3517 | 0.0938 | 0.1480 | 0.8395 | 0.9308 | 0.8828 |
| multi38 | mono | 0.7456 | 0.3347 | 0.4620 | 0.4615 | 0.0331 | 0.0617 | 0.7667 | 0.5664 | 0.6515 |

- 叠加原声上 `multi38` 七类 F1 0.6251@25/0.6508@50，与 `orig` 0.6230/0.6461 几乎持平；`joint36` 0.5958/0.6283、`mono36` 0.5727/0.6011 更低。三旋律 F1 上 `orig` 最高（0.8864），`multi38` 0.8694 次之，`joint36` 0.8422，`mono36` 0.7678。
- 叠加下混上 `orig` 从 0.6230 跌到 0.2993（召回 0.2204），三套新模型均高于 `orig` 下混（`mono36` 0.5728、`joint36` 0.5631、`multi38` 0.4388@25），但都仍明显低于各自原声输入，也低于 06 立体声冻结基线。四鼓在叠加中整体较弱（F1 0.0549–0.1480@25），主要误差来自 `ch` 漏检和旋律/鼓误报。

### 2.3 对 06 历史 joint/mixed 快照的对照（仅引用，不重训）

下表数字全部**直接引用 06 号归档快照** [`groove_eval.csv`](data/groove_eval.csv)（±25 ms，六测试段汇总），本页未重训或重评 06 的 `joint`/`mixed`：

| 06 快照模型（历史） | 纯鼓四类微 F1 | 纯鼓非鼓输出数 | 叠加七类 F1 |
|---|---:|---:|---:|
| `frozen` | 0.4899 | 555 | 0.6230 |
| `joint`（06） | 0.7287 | 33 | 0.6606 |
| `mixed`（06） | 0.7283 | 152 | 0.7983 |

**训练不同，不能把上表与本节新模型的差异当作训练方法优劣的直接比较**：06 `joint` 在合成材料之外加入六段真实 Groove 训练演奏；06 `mixed` 再加入六段鼓演奏与随机旋律叠加。本页 36 `joint36` 和 38 `multi38` 只用 First Time 原包合成种子 11–14 训练（36 为立体声+下混配对，38 为五宽度等权），没有用任何 Groove 训练音频或标签。因此本页 `orig` 对照 06 `frozen` 完全一致，而 `joint36`/`multi38` 与 06 `joint`/`mixed` 只是引用同口径快照作背景，不构成同训练条件下的消融；同时六个测试段已在 06 中使用过，仍属已见探索复测。

### 2.4 逐鼓手得失（六段各一名鼓手）

逐鼓手完整计数、四鼓/七类/三旋律 scope、两输入、两容差与相对 `orig` 的 `delta_hits/predicted/false_positive/false_negative/f1` 在 `raw/drummer_summary.csv`（本地材料）（384 行）。下面只列 ±25 ms 微 F1 与相对 `orig` 同输入条件的 ΔF1（正为提升、负为下降）：

**纯鼓四类（drums4）**

| 鼓手 | orig 原声 F1 | orig 下混 F1 | mono36 原声 Δ | joint36 原声 Δ | multi38 原声 Δ | mono36 下混 Δ | joint36 下混 Δ | multi38 下混 Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| drummer1 | 0.4125 | 0.3462 | -0.0676 | -0.0430 | -0.0540 | -0.0013 | -0.0286 | -0.0759 |
| drummer3 | 0.7283 | 0.7283 | -0.2066 | -0.1549 | +0.0005 | -0.2066 | -0.1549 | +0.0005 |
| drummer5 | 0.4085 | 0.2616 | -0.0357 | +0.0016 | -0.0139 | +0.1184 | +0.1084 | +0.0726 |
| drummer7 | 0.4072 | 0.5560 | -0.0869 | -0.1333 | -0.0464 | -0.2357 | -0.1941 | -0.0917 |
| drummer8 | 0.6501 | 0.4765 | -0.0787 | -0.0473 | -0.0700 | +0.0949 | +0.0723 | -0.1394 |
| drummer9 | 0.3846 | 0.3846 | +0.0184 | -0.0275 | -0.0590 | +0.0184 | -0.0275 | -0.0590 |

**叠加七类（all7）**

| 鼓手 | orig 原声 F1 | orig 下混 F1 | mono36 原声 Δ | joint36 原声 Δ | multi38 原声 Δ | mono36 下混 Δ | joint36 下混 Δ | multi38 下混 Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| drummer1 | 0.5181 | 0.0282 | -0.0076 | -0.0142 | +0.0094 | +0.4824 | +0.4447 | +0.2333 |
| drummer3 | 0.7025 | 0.1176 | -0.0119 | -0.0266 | +0.0134 | +0.5730 | +0.5079 | +0.2087 |
| drummer5 | 0.6267 | 0.5537 | -0.0890 | -0.0543 | -0.0135 | -0.0169 | +0.0296 | +0.0287 |
| drummer7 | 0.6631 | 0.5750 | -0.0884 | -0.0013 | +0.0282 | +0.0017 | +0.0577 | +0.0616 |
| drummer8 | 0.6077 | 0.0488 | -0.0362 | -0.0026 | +0.0000 | +0.5226 | +0.4727 | +0.2918 |
| drummer9 | 0.6349 | 0.0442 | -0.0306 | -0.0550 | -0.0166 | +0.5601 | +0.5000 | +0.2672 |

- 纯鼓原声上多数鼓手回退：`mono36` 仅在 drummer9 有 +0.0184 F1，`joint36` 仅 drummer5 微增 +0.0016，`multi38` 仅 drummer3 +0.0005（TP -20、FP -35、FN +20 的几乎持平）。下混纯鼓上 `mono36`/`joint36` 找回 drummer5 与 drummer8 的部分召回（ΔF1 +0.1184/+0.0949 与 +0.1084/+0.0723），但 drummer3、drummer7 明显回退。
- 叠加原声上 `multi38` 在 drummer1/3/7 小幅占优（+0.0094/+0.0134/+0.0282），在 drummer5/9 下降；`mono36`/`joint36` 多数鼓手低于 `orig`。叠加下混上三模型对 drummer1/3/8/9 明显挽回（`mono36` ΔF1 +0.48~+0.57），但这只是把 `orig` 下混极低基线（0.0282–0.1176）提高，仍低于原声基线；例如 drummer5 的 `mono36` 下混 ΔF1 为 -0.0169。

### 2.5 失败例

`raw/failures.csv`（本地材料） 共 96 行（4 模型×2 输入×2 容差×6 个确定性规则：纯鼓最差漏检/误报、纯鼓非鼓输出、叠加最差漏检/误报、叠加三旋律最差漏检；并列按段名/族名确定性取首个）。下表列 ±25 ms 关键失败例（完整数值含 ±50 ms 见文件）：

| 条件/规则 | 段/族 | 参考/预测/命中 | FP/FN | 说明 |
|---|---|---|---:|---|
| `orig` 原声纯鼓最差漏检 | `drummer5/eval_session/7` `ch` | 129/46/37 | 9/92 | 开镲余音与踏板漏检最重 |
| `orig` 原声纯鼓最差误报 | `drummer8/eval_session/7` `oh` | 0/63/0 | 63/0 | 同段 `oh` 全为误报（与 06 记录一致） |
| `orig` 原声纯鼓非鼓输出 | 六段合计，drummer8 单段最高 174 | 0/555/0 | 555/0 | 分解 bass=83、piano=355、lead=117 |
| `orig` 下混纯鼓最差漏检 | `drummer5/eval_session/7` `ch` | 129/0/0 | 0/129 | 下混下闭镲/开镲全漏 |
| `orig` 下混纯鼓最差误报 | `drummer7/eval_session/1` `kick` | 56/75/30 | 45/26 | 反复鼓点被拆成额外 kick |
| `orig` 原声叠加最差漏检 | `overlay/drummer1/eval_session/1` `ch` | 62/20/3 | 17/59 | 叠加后额外打击乐误报与漏检共存 |
| `orig` 原声叠加最差误报 | `overlay/drummer3/session1/11` `ch` | 0/26/0 | 26/0 | 叠加旋律干扰下 `ch` 误报 |
| `mono36` 原声纯鼓非鼓输出 | 六段合计，drummer8 单段最高 242 | 0/1135/0 | 1135/0 | bass=373、piano=389、lead=373；高于 `orig` 的 555 |
| `multi38` 下混纯鼓最差漏检 | `drummer8/eval_session/7` `ch` | 125/2/1 | 1/124 | 下混端 `multi38` 召回仅 0.2436（四类） |
| `multi38` 下混叠加最差漏检 | `overlay/drummer3/session1/11` `lead` | 96/28/28 | 0/68 | 三旋律下混召回 0.5395，lead 漏检突出 |

- 失败例并非单段偶然：纯鼓非鼓误报在所有原声/下混条件下都存在，`mono36`/`joint36` 甚至高于 `orig`；`oh` 在 drummer8 的误报、`ch` 在高频/踏板段的漏检、叠加下 `ch`/`piano`/`lead` 的混淆，是四模型共同的主要薄弱点。`failures.csv` 的 `drums_nondrum_outputs` 行直接给出每个条件六段合计及 bass/piano/lead 分族分解，均可在快照逐行复核。

## 3. 复算、测试与日志

项目根目录 PowerShell（先确认 `$d=Join-Path $env:TEMP 'auto-first-time-eval'` 下 `source.zip`、`groove` 与 `libs` 存在）：

```powershell
$d = Join-Path $env:TEMP 'auto-first-time-eval'
$env:PYTHONPATH = "$d\libs;research"

py -B research/groove_transfer.py --root "$d\groove" --archive "$d\source.zip" --out local/groove-transfer-39/build --snapshot research/data/groove_transfer.csv
py -B research/groove_transfer.py --root "$d\groove" --archive "$d\source.zip" --out local/groove-transfer-39/recompute-1
py -B research/groove_transfer.py --root "$d\groove" --archive "$d\source.zip" --out local/groove-transfer-39/recompute-2
py -B -m unittest discover -s research -p test_groove_transfer.py -v
py -B -m unittest discover -s research
py -B research/reproduce.py
```

- **主快照**：[`research/data/groove_transfer.csv`](data/groove_transfer.csv)，150,202 字节，1,344 数据行，SHA-256 `9ba82c1c5b415cb2c1315af642e0df804dea08a6fe1b76428f39affec7cc3bf9`；与 `local/groove-transfer-39/build/groove_transfer.csv`、`recompute-1/`、`recompute-2/` 三份输出逐字节一致。
- **本地明细**（`local/groove-transfer-39/build/raw/`（本地材料） 7 个 CSV，三处复算逐字节一致）：`channels.csv` 12 行/4,060 B SHA `37d3675b...2feeb0`；`models.csv` 4 行/1,381 B SHA `b225334f...a5b3d0`；`baseline_alignment.csv` 168 行/14,505 B SHA `b7d26584...12e9183`；`summary.csv` 80 行/6,632 B SHA `08c9881f...a1a7c53`；`nondrum_outputs.csv` 288 行/18,503 B SHA `8b6c6c1d...d3b306`；`drummer_summary.csv` 384 行/51,387 B SHA `44a1da48...acf89c1`；`failures.csv` 96 行/16,362 B SHA `cd667ff9...ac28f295`。全部完整 SHA-256 见 `logs/recompute-compare.log`（本地材料）（`RESULT=IDENTICAL`）。
- **实际退出码全部为 0**：构建 build.log（本地材料）（13.17 s，`snapshot_rows=1344 channels=12 baseline_match=168/168 summary=80 failures=96`）；两次新路径完整原始复算 recompute-1.log（本地材料）（14.07 s）、recompute-2.log（本地材料）（15.73 s）；字节/哈希比对 recompute-compare.log（本地材料）；专项 11 项 3.031 s targeted-tests.log（本地材料）；全量 341 项 293.397 s full-unittest.log（本地材料）；`reproduce.py` reproduce.log（本地材料）。模型文件、06/36/38 历史快照与 Groove 原文件哈希计算前后均未变化。
- **专项覆盖**：四冻结模型文件哈希/键/形状与不加载 06 joint/mixed；`orig` 原声 168 行逐字段复原 06 `frozen` 两容差及基线篡改拒绝；6×2×2×4×7×2 网格/唯一键/计数闭合；原始 bar 映射与 `groove_data.TEST` 顺序；立体声左右均值复制双声道与单声道保留+退化标记；真实 12 行声道/差异审计；四类/七类/三旋律微指标分母、`all7=drums4+tonal3`、非鼓输出排除与独立计数；逐鼓手差分及失败例闭合；原有/受保护/快照路径防覆盖；构建与两次新路径复算逐文件一致。

## 4. 局限与风险

- **已见六段探索复测，不是独立验证**：六个 Groove 测试段已在 06 使用，叠加混音仍使用同一 First Time 原包采样音色；虽然 36/38 新模型未用 Groove 训练音频或标签，本次没有新曲、未见音色、未见鼓手或真人标注，不能把结果当作独立验证或跨曲泛化。四个模型的训练来源不同，与 06 历史 `joint`/`mixed` 只能引用快照对照，不能当作同条件重训比较。
- **不调参/不路由/不改默认**：本页只测试已冻结文件，未改阈值、特征、权重、宽度或默认配置；未做显著性检验、置信区间或模型选择。`multi38` 仍是冻结对象，36/38 训练时的合成分布与真实录音差异仍可能存在。
- **声道与下混边界**：`mono` 只是左右均值复制双声道，不模拟有损单声道、相位抵消、声道不平衡、部分声道或播放器下混；原始两个单声道文件保留为 1 声道并标记退化，不把它们当作立体声下混成功案例。叠加中 1 声道纯鼓与立体声旋律层的声道混合保留原始广播结果，已逐段记录声道数与差异但不能外推到其他混音器。
- **匹配与可玩性**：±25/±50 ms 匹配只统计起音命中，不区分采样、声部选择正确性、可玩性或真人注意力；同一批六段与叠加窗口高度重叠，模型间差异为同批数据的描述性复测，未做训练/校准调参或新数据集验证。
- **产物范围**：仅新增 `research/groove_transfer.py`、`research/test_groove_transfer.py`、`research/39-groove-transfer.md`、`research/data/groove_transfer.csv`、`local/groove-transfer-39/` 内明细/日志/复算；README 只在原字节末尾追加 39 链接；未修改历史快照、旧模型、默认配置或规则，未联网、未提交、未外传，原始曲包仅本地使用。
