# 18 · 从漏检到跨曲选点

## 既有三曲结果复核

[第 17 号实验](17-sm5.md)的三首歌今后用于开发。保留原表 test 字段记录当时用途。[分解表](data/sm5_diagnosis.csv)和[补点表](data/sm5_hybrid.csv)均已从原始文件复算，与原表逐字节一致。

按十五谱等权平均，±25 ms 时间 F1 如下。

|方法|Goin' Under|Mecha-Tribe Assault|Springtime|平均|
|---|---:|---:|---:|---:|
|原模型|.4598|.3509|.5130|.4412|
|加节拍|.4836|.3590|.5691|.4706|
|频谱变化|.5399|.5209|.5018|.5209|
|补点|.4688|.5289|.5142|.5040|
|补点加节拍|.4986|.5569|.5886|.5480|

[补点](hybrid_audio.py)只引入距所有已知声部超过 25 ms 的频谱峰，按峰值中位数缩放，标为 unknown，不给这类点连续奖励。按谱累加，±50 ms 一对一匹配后未覆盖的参考点从 2442 降至 3。按 ±25 ms、100 ms 间隔、实际选点数计算，最优可达命中与实际命中的差距从节拍版的 568 增至补点加节拍的 1243。候选池变大也改变可达上限。Goin' Under 仍输给纯频谱。未知点不能充当已识别声部。

[离线分解](sm5_diagnosis.py)依次扣除宽容差未覆盖、收紧容差损失、间距损失、数量上限、填满指定数量的额外损失和排序差距。分解依赖顺序，参考答案只用于事后计算上限。Mecha 的模型路径仅 311 点，不能把与 315 点方案的全部差异归为排序。

## 复算

从项目根目录运行，使用[第 17 号研究](17-sm5.md)已校验的文件。三曲诊断依赖 NumPy、SciPy 和 SoundFile。以下命令沿用本机临时依赖目录。

~~~powershell
$env:PYTHONPATH="$env:TEMP\auto-first-time-eval\libs;research"
py -B research/sm5_study.py local/sm5 local/voices.npz local/check17.csv
py -B research/sm5_diagnosis.py local/sm5 local/voices.npz local/check18.csv
py -B research/sm5_diagnosis.py local/sm5 local/voices.npz local/check18h.csv --hybrid
~~~
