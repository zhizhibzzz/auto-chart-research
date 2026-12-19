# 19 · 同一段混音，学习吉他起音还是谱面取舍

## 数据与隔离

[Debian 原包目录](https://deb.debian.org/debian/pool/main/f/fretsonfire-songs-sectoid/)中的 1.dfsg 原包约 30 MB。[清单](https://deb.debian.org/debian/pool/main/f/fretsonfire-songs-sectoid/fretsonfire-songs-sectoid_1.dfsg-6.dsc)给出 SHA-256，[读取器](sectoid.py)锁定该值。四份 License.txt 均署 Copyright (c) 2007 by Sectoid，MIT 授权，保留原包及许可，仅本地使用。[作者与打包者通信](https://bugs.debian.org/cgi-bin/bugreport.cgi?bug=383316)。曲包有游戏 MIDI 谱，未核实每档具体人工编辑过程。

训练固定 Escape from chaosland 和 Feelings，验证 Metal madness，测试 War of freedom。按完整作品划分，分轨和所有难度随曲走。四首同作者，无法验证跨作者泛化。两轨等长、44.1 kHz 双声道，混音取逐样本算术平均，不做分轨响度归一化。按 MIDI 变速积分，以 72、84、96 为各档五键起始音高，合并同刻正力度起按，忽略尾音。11 档只有 9 条独特时间序列，测试曲三档完全相同。

## 先冻结方法，再比较

[实验](sectoid_study.py)沿用第 17 号频谱峰、5 ms 补偿、每秒 3 点与 100 ms 间距。混音方案共用候选和路径求解器，基线按频谱峰强度排序。另用原检测器的和差频带上下文与对数峰强度做输入，仅在训练曲上标准化并拟合两列岭回归，正则系数 100。第一列预测 ±25 ms 吉他轨最大频谱变化经候选中位数缩放后的对数强度，第二列预测 ±25 ms 内有无最高档谱点。预测仅用于排序。分轨单听两列对照独立取峰，均不可用于纯混音推理。

[验证逐档](data/sectoid_validation.csv)和[测试逐档](data/sectoid_test.csv)均按 ±25 / ±50 ms 一对一匹配。下表仅列最高档时间 F1。

|方法|验证 25|验证 50|测试 25|测试 50|
|---|---:|---:|---:|---:|
|混音频谱|.0416|.5317|.0082|.5580|
|吉他强度监督|.0722|.5580|.0955|.4494|
|谱点监督|.2341|.4902|.2519|.4510|
|仅吉他轨|.5252|.7571|.3342|.6519|
|仅伴奏轨|.0197|.5208|.0000|.5630|

测试曲混音候选在 ±25 ms 最多覆盖 406/691。三种混音策略都选 524 点，分别命中 5、58、153 次。放宽容差后为 339、273、274 次。[事后偏差审计](data/sectoid_audit.csv)按预测减最近参考计算，混音基线 330 点晚 25–50 ms，仅 4 点早同等幅度。伴奏单轨有 342 点落在晚侧。该审计允许复用参考，仅用于偏差描述。没有按谱校时。现有证据无法区分鼓与吉他的演奏时差、谱面基准偏移及峰值检测延迟。较高的严格命中不能证明识别了吉他，更不能证明玩家偏好。

## 复算与听辨

使用已有临时库环境。输出需新路径。仅在缺少原包时从上述 Debian 目录下载，保留各曲许可。训练每次在内存重建，不覆盖模型。

~~~powershell
$env:PYTHONPATH="$env:TEMP\auto-first-time-eval\libs;research"
$p="local/sectoid.tar.gz"
if (!(Test-Path $p)) { Invoke-WebRequest "https://deb.debian.org/debian/pool/main/f/fretsonfire-songs-sectoid/fretsonfire-songs-sectoid_1.dfsg.orig.tar.gz" -OutFile $p }
py -B research/sectoid_study.py $p local/validation-repeat.csv
py -B research/sectoid_study.py $p local/test-repeat.csv --split test
py -B research/sectoid_audit.py $p local/audit-repeat.csv
py -B research/sectoid_listen.py $p local/blind-repeat
~~~

验证曲 30–45 秒，原混音（本地材料） · A（本地材料） · B（本地材料） · C（本地材料）。各版本仅叠加相同点击音，随机排列。先记录跟随吉他的容易程度、明显抢拍或拖拍的位置、想保留的留白和无法区分之处，再看同目录 key.csv。未收集真人反馈。

## 后续顺序

1. 优先增加其他作者、有明确谱师署名和许可的分轨或逐采样曲目。按作品与改编关系分组，另留未查看的作者。此轮测试结果已公开给研究者，后续据此修改的方法需要新留出集。
2. 在训练曲用合成已知起音和吉他静音对照，分开估计检测延迟、目标声部可辨性和谱面偏移。保留原始双容差计分，禁止使用测试谱逐曲校准。
3. 固定时刻和预算比较目标声部移除前后的评分，再研究乐句边界切换与密度。维持默认连续奖励 0.15。试听优先覆盖两种容差排名相反的片段，独立记录真人判断。
