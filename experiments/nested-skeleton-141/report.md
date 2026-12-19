# 141 · 三档时间骨架与降档保留

> 本页保留原实验结果和当时的复算记录。公开版的运行范围与缺少的输入见[复现指南](../../REPRODUCE.md)。

**工程通过，科学主判据未通过。** 强制沿用同一组起音，保证了三档时间的精确包含。但在 7 首有多个独特难度的已见歌曲中，轻量档对参考保留点的 F1 只有 4 首提高，未达预注册的 5 首。另 2 首持平（Escape from chaosland、Metal madness），armygeddon 下降。两作者均值未降。保留全部反例，默认 0.15 不动。

| 方法 | 三档 F1 ±25 ms | ±50 ms | 轻量档保留点 F1 | 保留点召回 | 轻量点也在标准档 |
|---|---:|---:|---:|---:|---:|
| 分别生成 | .387148 | .586257 | .364347 | .346070 | .969355 |
| 逐档取子集 | .388035 | .587655 | .368011 | .349734 | 1 |
| 重复标准档 | .370357 | .568497 | .366529 | .432134 | 1 |

重复标准档使用更多点比对最低档，召回较高。独立生成的轻量点原本就有约 97% 在标准档。强制嵌套对时间 F1 的平均影响不足 0.001。25 ms 匹配下，参考最低档仅 Escape from chaosland 有 8 个点不在最高档，其余六首为零。这里的档间重合很高，不能据此把严格包含规定为普遍制谱原则。只对起按时刻计分，不识别乐器、长音长度、动作价值或真人偏好。

## 复核与范围

- Sectoid 与 Muldjord 各 4 首，沿用 138 本地许可与来源，吉他和伴奏等权混合。War of freedom 仅有一个独特档，列入诊断。档位映射和等权见 plan.md。不同于 138 至 140 的固定路径全档评分，不能横向相减。
- 48 条路径均满足间距和预算。Escape from chaosland 整曲从立体声重建，5,743 个候选及 138 的十组数组与冻结表吻合。其余七首直接使用 138 的纯音频候选。冻结路径 SHA-256 为 a26fa6b2c3b4db8caf7ae83d2c0b1f7e8c133e4e0d8b730f237a30122a60f91f。
- logs/tests.log 原始 5 项通过，首测独占 fixture。新增 test141_v2.py 仅改为每次独占新的临时夹具目录，未覆盖初次证据。用 py -B -m unittest discover -s local/nested-skeleton-141 -p test141_v2.py -v 再次 5 项通过。
- evaluate141.py 接收路径外锚与不存在的输出目录。run1/evaluation 与 recalc 七文件逐字节一致。audit141.py 接收同一外锚，独立检查路径最优性、间距、匹配、宏平均与判据，见 logs/audit.log。逐项差值见 run1/evaluation/deltas.csv，全部 450 条评分见 all_tiers.csv。

## 本地使用

从项目根目录执行，将下面的输入改为有权使用的普通立体声文件，输出目录必须不存在。

~~~powershell
$d = Join-Path $env:TEMP 'auto-first-time-eval'
$env:PYTHONPATH = "$d\libs;research"
py -B experiments/nested-skeleton-141/skeleton.py input.wav output-demo
~~~

onsets.csv 含所有候选。读取 nested_light、nested_standard 或 nested_dense 等于 1 的行，onset_ms 为相对音频开头的毫秒数。independent 三列供对照。F、H 与 FH 仅代表频谱变化、窄带增长和两种检测同时出现。summary.json 给出各档预算、实际个数与最短间距。工具依赖项目内已锁源码，全曲离线处理，动态规划的内存随候选数和预算的乘积增加。仅为研究原型，不含键位。
