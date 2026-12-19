# 独立鼓演奏与混音迁移

[首页](../README.md) · [固定音源清单](data/groove_sources.csv) · [逐演奏逐类计分](data/groove_eval.csv) · [原模型](05-voices.md)

## 模型选择

暂时保留原模型。加入真实演奏数据后，对电子鼓音源的适应有明显收益，但对原曲会丢失部分起音。没有一个版本在所有条件下占优。三个模型共用相同的音频分析入口。

| 模型 | 纯鼓四类 F1 | 纯鼓非鼓类误报数 | 叠加混音七类 F1 | First Time 七类 F1 |
|---|---:|---:|---:|---:|
| frozen 原模型 | 0.4899 | 555 | 0.6230 | 0.8243 |
| joint 加入六段鼓演奏 | 0.7287 | 33 | 0.6606 | 0.7482 |
| mixed 再加入随机旋律叠加 | 0.7283 | 152 | 0.7983 | 0.7358 |

按 ±25 ms 一对一匹配，汇总同组命中数后计算微平均 F1。纯鼓四类只计底鼓、军鼓、开镲、闭镲。误报数为同一批 159.30 秒鼓录音中 bass、piano、lead 三类输出总数。七类 F1 包括这三类。完整表还保留 ±50 ms。模型不能据此推断人类注意力。

## 音源与划分

独立数据来自 Google LLC 的 [Groove MIDI Dataset v1.0.0](https://magenta.tensorflow.org/datasets/groove)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。源数据为真人鼓手演奏的电子鼓音频和对齐 MIDI。本实验选取片段、重采样、重新混音并提取事件统计。仅保存派生指标和文件哈希，原始录音在本机缓存。另用 DJ AE 的 [First Time 原包](02-evidence.md)重建旧实验。

- 官方 train 中取鼓手 4、6、10 各两段。官方 test 中取鼓手 1、3、5、7、8、9 各一段。双方没有共同鼓手，但测试集有重复演奏曲型，设备音色也可能共享。未对整套数据计算排名。
- 依官方映射，36 为 kick，38/40/37 为 snare，46/26 为 oh，42/22/44 为 ch。忽略其他 MIDI 音符，按实际速度变化换算毫秒，同类同刻去重。踩镲归入闭镲会增加难以听清的参考事件。
- frozen 完全沿用原参数。joint 保留原来的四段合成训练材料，加入六段鼓演奏。mixed 额外加入同六段鼓演奏各一次，并叠加由原库随机触发的低音、钢琴和主旋律。新增样本均按 10 ms 帧标记，仍用原阈值和岭系数。测试 MIDI 仅用于计分。
- 叠加测试按清单次序，将六段测试演奏的开头与 7K A 从 #001、009、025、033、041、049 开始的八小节旋律层分别配对。只保留这八小节内启动的三类旋律采样。两层均方根相等，未强行对拍。该对照测试并发声音竞争，不能替代独立发行歌曲。mixed 是看到前两版表现后追加的探索，尚待新数据验证。

## 失败案例

纯鼓测试只有 14 次开镲，三版在 ±25 ms 下均未命中。joint 的 57 次开镲误报中，有 50 次来自鼓手 8 的同一段演奏。后续应分开检查踏板、边击和镲片余音。叠加测试中，joint 只找回 708 次旋律起音中的 494 次，mixed 找回 634 次，但后者在原曲四类鼓上的 F1 下降到 0.5731。实际使用中应保留分声部结果并另设验证集，避免按测试曲目身份切换模型。

## 复算

使用 Python 3.10+、NumPy、SciPy、SoundFile 和 mido。按需下载脚本另需 remotezip 与 requests。原始 ZIP 通过 HTTP 范围请求读取，下载后校验 24 个文件的 SHA-256。已有官方解压目录可跳过下载步骤，指定含 info.csv 的 groove 目录。

```powershell
py -B research/groove_data.py local/groove
py -B research/groove_eval.py local/groove "D:\BMS\first_time.zip" local/voices.npz local/voices-joint.npz local/groove-check.csv
py -B research/groove_summary.py
py -B research/voice_audio.py local/sections/tail.wav local/voices-joint-mixed.npz local/tail-mixed.csv
py -B -m unittest discover -s research
```

汇总命令读取已归档的评估表。复算表写入 local/groove-check.csv，可与归档逐行比较。联合模型自动在同一目录生成带 -mixed 后缀的第三版模型。
