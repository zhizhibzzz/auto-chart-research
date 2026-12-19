# 36 · 同合成事件配对训练：下混缓解与立体声代价

[返回首页](../README.md) · [05 声部检测](05-voices.md) · [34 混音覆盖](34-mix-choice-coverage.md) · [35 Side/Mid 消融](35-side-ablation.md) · [复算脚本](paired_voice_fit.py) · [专项测试](test_paired_voice_fit.py) · [主快照](data/paired_voice_fit.csv) · 本地明细、模型与日志（本地材料）

本页在同一批合成事件流上检验：把原立体声与左右均值复制双声道的特征**配对**训练，能否缓解固定检测器的下混失效，以及为立体声付出多少代价。原模型 `local/voices.npz` 完全冻结作基线；另训一个单声道专用模型与一个配对联合模型，均使用原 672 维特征布局；三个模型都在原立体声与均值复制双声道两种输入上测试。结论均为同曲、同原包、已见音色上的事后开发诊断，**不是独立验证**，未用实谱训练或调阈值。

## 1. 固定输入、生成器与三个模型

- **原包与基线**：`TEMP/auto-first-time-eval/source.zip`，1,431,706 字节，SHA-256 `1c7fe9af27b4c3e1fb9d7aa8b8a10f6e8b975b6103210b0dad8662ba2b4c8349`。只读核对 34 号 7 个固定文件、35 号 264 行快照（SHA-256 `497c420b4f668536270c48f76ba742a40e44d007c667b6742b3a15f3b8e71d7c`）、原模型 SHA-256 `4ea3b7dae1b32e1ae1a974576d4c954f58089becd59a88010a778fb21a847ace`。
- **基线端点逐项复原 34/35**（`raw/baseline_alignment.csv`（本地材料），12 项全部 `mismatches=0`）：三组 96 秒 float64 PCM 哈希与 29/34 一致；原模型预测行 7,132 条、族匹配 42 行、参考起音匹配 8,986 行、族对状态 7,710 条、34 号覆盖快照 32 行、35 号端点快照 88 行逐字段一致；6 次直接调用 `voice_audio.predict` 与特征预测逐行一致；计算前后原模型文件哈希不变。
- **独立生成器与配对特征**：`paired_voice_fit.synthetic_pair` 按 `voice_study.synthetic` 的原 RNG 调用顺序重建 PCM；不启用移调增广。每个种子生成 40 秒 44.1 kHz 立体声 PCM 与 `4000×7` 标签，再对**同一 PCM**同时提取原立体声特征与 34 号均值复制双声道（`(L+R)/2` 复制到左右）特征，均为 `4000×672`。种子 11–14 训练，种子 15 合成校准；每个种子的 PCM、标签与原声特征与旧函数逐元素相等，下混特征的 336 个 Side 列精确为 0（专项测试覆盖种子 11–15；`raw/training_seeds.csv`（本地材料） 共 10 行）。**未使用任何实谱音频或标签做训练或阈值校准。**
- **中心化岭回归**：对输入矩阵 `X`、标签 `Y` 取 `center=X.mean(0)`、`bias=Y.mean(0)`，解 `(XcᵀXc+λI)w=XcᵀYc`。
  - 单声道专用（`mono`）：只用种子 11–14 的下混特征与标签（16,000 行），`λ=10`。
  - 配对联合（`joint`）：每个种子的原立体声与下混特征、同一标签各堆叠一次（32,000 行，两输入等权），`λ=20`。两次堆叠乘 2 的同时正则乘 2，以保持每事件正则权重不变；当两输入完全相同，`λ=20` 的堆叠解与 `λ=10` 的单输入解等价（专项测试逐项验证中心化、堆叠及倍增加罚的等价性）。
- **阈值网格与并列规则**：沿用 05 的逐族候选 `np.arange(.01,.51,.01)` 共 50 档，最大化 `2·TP/(预测数+参考数)`，**并列取最小阈值**。`mono` 只在种子 15 的合成下混特征校准；`joint` 在同一合成校准事件的原声与下混两输入上**分别与同一参考做 ±2 帧匹配，再合计 TP、预测数与参考数（参考数×2）求共享阈值**，不跨输入拼接预测。原模型阈值冻结不重校准。新阈值见 `raw/thresholds.csv`（本地材料）：mono（bass/piano/lead/kick/snare/oh/ch）为 `0.18/0.14/0.16/0.18/0.20/0.20/0.16`，joint 为 `0.19/0.14/0.19/0.19/0.20/0.19/0.16`。
- **模型文件**：新模型仅保存在本地新路径 mono.npz（本地材料）（SHA-256 `6ac0bc5ec375eac708e18c2614b209d4cb521f90812665143dd32e14a68f88b5`，权重哈希 `50c67d3d...`）与 joint.npz（本地材料）（SHA-256 `b2f71794db9556dd2898f66edbfdbb174a8d0e71fff5f248658e94c305f9ac26`，权重哈希 `97c349de...`）。

## 2. 评估口径与端点路由

完全复用 34/35 的三组 96 秒 PCM（G6 代表 5KN、G2 代表 5KA、G1 代表 14KA）、4,493 个参考起音、3,855 个唯一组时刻族对及逐谱方向票；每组每输入按族独立做 ±25 ms 全局一对一匹配（先最大匹配数、再最小绝对偏差、确定性并列）。逐族 `TP/FP/FN` 满足 `参考=TP+FN`、`预测=TP+FP`；`P=TP/预测`、`R=TP/参考`、`F1=2TP/(2TP+FP+FN)`；微平均由七族计数合并。族对覆盖沿用 `both/only_one/none`，一致对把 `only_one` 拆为 `only_selected/only_background`，并保留 `conflict/no_vote`。三模型×两输入共 6 个直接条件；另报两个路由端点行。

**端点路由规则**：仅当两声道逐样本完全相等（`L[t]==R[t]` 对全部帧）时用 mono 专用模型，否则用原模型；不做近单声道、相关性或相位推断。实际三组立体声 96 秒各 4,233,600 帧中有 4,233,040 个样本声道不同（最大差 0.96985/1.01647），路由到原模型；均值复制双声道逐样本相等（0 个不同），路由到 mono 专用模型。故路由端点结果为**原模型立体声（无损）＋单声道专用下混**，快照 `routed_stereo`/`routed_mono` 分别逐字段等于 `orig_stereo`/`mono_mono`（`raw/routing.csv`（本地材料），6 行）。专项测试另验证仅相差 1e-12 的近单声道输入仍路由到原模型。18 段评估特征全部 9,600 帧非空，非空门控移除 0，本机模型无 `hat_bank`。

## 3. 结果

### 3.1 G6+G2 微平均与族对覆盖

| 条件（模型·输入） | 微 P | 微 R | 微 F1 | TP | FP | FN | 全部族对 both/only/one none | 一致对 both/sel/bg/none | 冲突对 both/only/none |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 原模型·立体声 | 0.798792757 | 0.818275507 | 0.808416766 | 2382 | 600 | 529 | 1744/652/90 | 1261/450/104/78 | 51/2/0 |
| 原模型·下混 | 0.468942361 | 0.287873583 | 0.356747552 | 838 | 949 | 2073 | 296/1215/975 | 208/953/26/706 | 17/22/14 |
| 单声道专用·立体声 | 0.733768464 | 0.733768464 | 0.733768464 | 2136 | 775 | 775 | 1476/905/105 | 1009/696/96/92 | 50/3/0 |
| 单声道专用·下混 | 0.729969315 | 0.735486087 | 0.732717317 | 2141 | 792 | 770 | 1487/896/103 | 1018/692/93/90 | 50/3/0 |
| 配对联合·立体声 | 0.743263251 | 0.862246651 | 0.798346056 | 2510 | 867 | 401 | 1932/528/26 | 1392/360/116/25 | 51/2/0 |
| 配对联合·下混 | 0.765681910 | 0.649948471 | 0.703084355 | 1892 | 579 | 1019 | 1196/1038/252 | 833/773/74/213 | 51/2/0 |
| 路由端点·立体声 | 0.798792757 | 0.818275507 | 0.808416766 | 2382 | 600 | 529 | 1744/652/90 | 1261/450/104/78 | 51/2/0 |
| 路由端点·下混 | 0.729969315 | 0.735486087 | 0.732717317 | 2141 | 792 | 770 | 1487/896/103 | 1018/692/93/90 | 50/3/0 |

要点：

- **下混失效主要被单声道专用训练修复**：下混输入微 F1 从原模型 0.3567 升到 mono 专用 0.7327（TP 838→2141、FN 2073→770，FP 949→792），P/R 更均衡；全部族对 `both` 296→1487、`none` 975→103，一致对 `both` 208→1018。
- **配对联合也大幅缓解下混，但低于单声道专用**：下混微 F1 0.7031（比原模型 +0.3463），P 0.7657 高于 mono 专用的 0.7300，R 0.6499 较低；全部族对 `both` 1196、`none` 252，一致对 `both` 833。联合在约 32,000 行上同时拟合两输入，权重在声部间重新分配。
- **立体声代价**：联合在立体声上微 F1 0.7983 比原模型 0.8084 略降 0.0101：R 0.8183→0.8622（TP +128），但 P 0.7988→0.7433（FP +267），即用更多假阳性换召回；一致族对 `both` 1261→1392，`only_selected` 450→360。若把 mono 专用直接用于立体声，微 F1 降到 0.7338（-0.0747，P=R=0.7338）。**端点路由因此保留立体声原模型 0.8084，并在下混端点取得 0.7327（+0.3760）**。
- **分组方向一致**（逐族/分组完整表在 [主快照](data/paired_voice_fit.csv)）：G6 原立体声/原下混/mono 下混/联合立体声/联合下混微 F1 为 0.7910/0.3569/0.7071/0.7778/0.6987；G2 为 0.8243/0.3566/0.7555/0.8172/0.7070；G1 为 0.8245/0.3568/0.7553/0.8171/0.7068。G1 仅单谱，其“一致”只是单票字面分类。

### 3.2 逐族结果（G6+G2）

| 族 | 原立体声 F1 | 联合立体声 F1 | 原下混 F1 | mono 下混 F1 | 联合下混 F1 |
|---|---:|---:|---:|---:|---:|
| bass | 0.8504 | 0.8278 | 0.4513 | 0.8139 | 0.7944 |
| piano | 0.6759 | 0.6489 | 0.5211 | 0.5709 | 0.5605 |
| lead | 0.9742 | 0.9005 | 0.0206 | 0.8783 | 0.8939 |
| kick | 0.9662 | 0.9745 | 0.7220 | 0.9567 | 0.9647 |
| snare | 0.7500 | 0.8828 | 0.5191 | 0.8449 | 0.8258 |
| oh | 0.8917 | 0.8005 | 0.2710 | 0.8859 | 0.8847 |
| ch | 0.6902 | 0.7348 | 0.0000 | 0.5154 | 0.4040 |

- **单声道专用在下混恢复七族检出**（G6+G2，原下混→mono 下混 TP/FP/FN）：bass 51/0/124→164/64/11，piano 315/489/90→312/376/93，lead 6/0/570→574/157/2，kick 287/221/0→287/26/0，snare 129/239/0→128/46/1，oh 50/0/269→299/57/20，ch 0/0/1020→377/66/643。`ch`、`piano` 假阳性仍偏高（`ch` P 0.851、R 0.370；piano F1 仅 0.5709），说明恢复的是检出覆盖而非精确定位/零误报。
- **联合立体声的代价集中在 `lead`/`oh` 假阳性**：原立体声→联合立体声，`lead` FP 20→126、TP 566→575，F1 0.9742→0.9005；`oh` FP 70→156，F1 0.8917→0.8005；`piano` FP 216→280、F1 0.6759→0.6489；`bass` FP 21→70、F1 0.8504→0.8278。改善项为 `snare` FP 86→33、F1 0.7500→0.8828，`ch` TP 626→701、F1 0.6902→0.7348，`kick` F1 0.9662→0.9745。
- **联合下混对比单声道专用**：联合 P 更高（FP 579 对 792），但 `ch` TP 264 对 377（FN 756 对 643），`lead` TP 480 对 574，`oh` TP 284 对 299，因此整体 F1 0.7031 对 0.7327。完整逐族 P/R/F1/TP/FP/FN 及 G6/G2/G1/G6+G2 四 scope 在 [主快照](data/paired_voice_fit.csv)（384 行）与 `raw/family_metrics.csv`（本地材料）（168 行）。

### 3.3 冲突对与退化/改善例

冲突族对仅 G6 有 53 对（G2/G1 为 0）。下混输入上，单声道专用把冲突对 `both` 从 17 提到 50、`none` 14 降到 0（转移：15 对保持 both、2 both→only_one、21 only_one→both、1 only_one 保持、14 none→both），联合下混为 51/2/0（both 16 保持、21+14 提升、1 退回）；单声道专用仍有 3 对、联合仍有 2 对未能双方检出，检测覆盖不能替代方向裁决。

`raw/examples.csv`（本地材料） 保留 13 例（确定性取首个匹配）：`specific_example` 为 G6 `#013+3/8` `lead/oh`（3:2 冲突），原立体声 both、原下混 none、mono 与 joint 两输入的 4 个条件均 both；6 个 34/35 失败例（`fail_*`）逐行同 34 号；新增改善/退化例：

- 改善（下混）：`improve_mono_specialist_both` G6 `#008+0` `lead/snare`（一致 0:4 选 snare），原下混 only_selected→mono 下混 both；`improve_mono_specialist_conflict_both` G6 `#009+3/8` `lead/oh`（冲突 2:2），原下混 none→mono 下混 both（联合下混也 both）。`improve_joint_mono_both` 同取 G6 `#008+0`，原下混 only_selected→联合下混 both。
- 退化（立体声代价/联合权衡）：`degrade_stereo_cost_joint` G6 `#027+5/8` `bass/piano`（一致 0:4 选 piano），原立体声 both→联合立体声 only_background；`degrade_stereo_cost_mono_specialist` G6 `#009+1/8` `oh/ch`（一致 2:0 选 oh），原立体声 both→mono 专用立体声 only_selected（联合立体声仍 both）；`degrade_joint_mono_vs_specialist` G6 `#008+7/8` `lead/snare`，mono 下混 both→联合下混 only_selected。

## 4. 复算、测试与日志

项目根目录 PowerShell（先确认 `$d=Join-Path $env:TEMP 'auto-first-time-eval'` 下 `source.zip` 与 `libs` 存在）：

```powershell
$d = Join-Path $env:TEMP 'auto-first-time-eval'
$env:PYTHONPATH = "$d\libs;research"

py -B research/paired_voice_fit.py          # 只读快照闭合与固定基线核对
py -B -m unittest discover -s research -p test_paired_voice_fit.py -v
py -B -m unittest discover -s research
py -B research/reproduce.py

py -B research/paired_voice_fit.py --first-time "$d\source.zip" --out local/paired-voice-36/recompute-1 --raw-out local/paired-voice-36/recompute-1/raw --model-dir local/paired-voice-36/recompute-1/models
py -B research/paired_voice_fit.py --first-time "$d\source.zip" --out local/paired-voice-36/recompute-2 --raw-out local/paired-voice-36/recompute-2/raw --model-dir local/paired-voice-36/recompute-2/models
```

- **主快照**：[paired_voice_fit.csv](data/paired_voice_fit.csv)，384 数据行（8 条件×4 scope×[7 族+1 微平均+4 覆盖类]），63,028 字节，SHA-256 `b4ba74d523b788b55dd345468ffbf6514d2eec402f6c7f820b098b4d59d23e35`；与 `local/paired-voice-36/build/`、`recompute-1/`、`recompute-2/` 三份逐字节一致。
- **明细文件**：`local/paired-voice-36/build/raw/` 共 18 个 CSV（与 `recompute-1/raw/`、`recompute-2/raw/` 逐字节一致）：`training_seeds.csv` 10、`models.csv` 3、`thresholds.csv` 21、`pcm_hashes.csv` 3、`routing.csv` 6、`gate_summary.csv` 18、`family_matching.csv` 126、`matched_onsets.csv` 26,958、`predictions.csv` 24,782、`pairs.csv` 23,130、`pairs_wide.csv` 3,855、`family_metrics.csv` 168、`micro_metrics.csv` 24、`coverage_summary.csv` 96、`paired_transitions.csv` 720、`paired_transitions_consistent_side.csv` 320、`examples.csv` 13、`baseline_alignment.csv` 12。
- **原包两次完整重训**：`recompute-1`、`recompute-2` 各在新路径从头生成特征、训练、校准阈值并复算，退出码均 0；`logs/recompute-compare.log`（本地材料） 核对四份快照逐字节一致、18 个 raw CSV 三份逐字节一致、`mono.npz`/`joint.npz` 全部数组（`names/center/bias/weights/thresholds`）三份精确相等且模型文件字节哈希一致（mono `6ac0bc5e...`，joint `b2f71794...`）。
- **实际退出码均为 0**：构建见 logs/build.log（本地材料）（16.3 s）；只读核对 logs/check.log（本地材料）；专项 8 项 63.719 s logs/targeted-tests.log（本地材料）；全量 309 项 193.686 s logs/full-unittest.log（本地材料）；`reproduce.py` logs/reproduce.log（本地材料）；两次复算 logs/recompute-1.log（本地材料）、logs/recompute-2.log（本地材料）。
- **专项 8 项覆盖**：独立生成器与 05 逐种子 PCM/标签/原声特征（种子 11–15）相等、同 PCM 配对上下混特征；中心化岭回归显式解、`λ=20` 双输入堆叠与 `λ=10` 单输入等价、倍增加罚等价；05 阈值网格/并列取最小阈值、mono 校准忽略立体声输入、joint 两输入分别匹配后参考数×2（与拼接预测的对照）、±2 帧含边界；路由仅逐样本完全相等（近单声道 1e-12 路由原模型、非法形状拒绝）；快照固定基线/闭合与多类篡改拒绝；raw 明细与快照/覆盖转移回聚闭合；已有目录、非空 raw/model、`research/data` 及 34/35 历史目录防覆盖；原包两次新路径复算权重数组与 CSV 一致。

## 5. 局限与风险

- **同曲已见音色**：只使用《First Time》原包采样库合成训练混音与同库三组 96 秒混音，没有跨曲、跨音源、录音或未见音色留出；所有数字都是同曲开发诊断，**不是独立验证**，不能外推到其他作品或真人“选音/注意力”规律。
- **配对训练仅验证本生成器分布**：两输入来自同一合成事件且共享标签；下混缓解依赖该配对与当前特征/模型，不代表一般下混物理原因，也不保证其他混音密度、声场或采样库仍成立。未做权重扫描、损失权重或增广对比，`λ=10/20` 为按规则预设未调参。
- **路由只认精确相等**：`L==R` 逐样本比较不是近单声道检测器；单声道有损、相位相关、部分声道或播放器下混都不会被识别，仍走原模型。近单声道测试只为界定边界，不能推断近单声道表现；直接把 mono 专用模型用于本数据立体声会使微 F1 从 0.8084 降至 0.7338。
- **诊断口径边界**：阈值与合成分数不是概率；校准仅单个合成种子 15，网格并列规则虽固定但阈值不确定性与置信区间未估计；族对覆盖只表示 ±25 ms 匹配内的检出状态，`both` 不代表应采哪一族，冲突对仍不能裁决。G1 仅单谱，“一致”不是跨谱共识；背景与可玩参考仍共同参与匹配，未知族仍留在音频中。
- **产物范围**：原模型、34/35 历史文件、默认配置与规则均未修改；未提交、未联网、未外传。新模型、明细与日志仅保存在 `local/paired-voice-36/`，主快照新增于 `research/data/paired_voice_fit.csv`，原始曲包仍仅本地使用。
