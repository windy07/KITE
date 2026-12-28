[中文首页](../README.md) · [English](../README.en.md) · [中文论文](../paper/KITE_zh.pdf) · [复现指南](../docs/reproduce.md)

# 从论文图表找到原始读数

直接查看论文表 II 时，请打开 [summary_methods.csv](summary_methods.csv)。它包含 14 个条件 × 6 种方法共 84 行，`config` 保留了入表的具体配置。若要更换判决口径或做配对分析，可从以下三层数据开始。

| 数据 | 规模 | 读法 |
| --- | ---: | --- |
| [实验逐场表](scenes.csv.gz) | 81,180 行 | 一项任务可能有默认与标定两种读出。按 `block, family, snr, i, arm` 去重为 52,980 项任务。同场各方法共享 `input_id`。 |
| [独立重评分表](rescored_scenes.csv.gz) | 73,400 行 | 比较块的 36,700 个读出各含限报与不限报两行。按 `rule`、`capped` 和配置筛选后再汇总。 |
| [逐帧样例](examples/) | 34 个 NPZ | 保留真值、报告、指标和可用诊断，覆盖 6 个场景键。相同观测下的不同方法各存一个文件。 |

两个压缩表都是 UTF-8 CSV，可直接用 `pandas.read_csv` 读取。另有[论文数字](numbers.json)、[六目标逐帧序列](dense_series.npz)和[标定门限](thresholds.json)。仓库没有保存每场的原始 IQ，完整复现实验时由[场景生成器](../code/r14_scenes.py)按固定随机流生成。

## 表 II 的比较口径

每帧先按对应规则读出，若超过该场景允许的最大目标数，则按得分由高到低截取，同分按原顺序保留。单目标、双目标和六目标的上限分别为 1、2、6。这个上限在同一条件内保持固定，不随逐帧真实目标数变化。

- `rule=kite` 表示跟踪器实际公开的报告。`own` 表示对照的默认读出，`cal` 表示使用独立空场标定的门限。`member-w` 还获知了场景中最弱目标的标称强度。
- `capped=1` 对应论文限报口径，`capped=0` 保留门限后的全部报告。每个条件、每种方法在同组试验中选择平均位置 GOSPA 最小的配置。该选择用到了评测结果，适合呈现对照的有利工作点，不能当成部署前已知的配置。
- 正确报告要求位置误差小于 10 m、速度误差小于 1 m/s，并逐帧进行一对一匹配。目标首次出现帧计为 0，始终未匹配则记完整存活帧数。`found` 为找到的目标比例。表中 `found30` 仅用于图 5 的单目标条件。
- 位置 GOSPA 采用 $p=2$、$c=50$ m、$\alpha=2$，先逐帧计算再取平均。表中 `through` 要求从交会前一帧起持续正确报告两个目标且标号保持不变。
- −44 dB 单目标完整组含 400 场。外部比较和回溯消融使用其中配对的 200 场，各含 100 场直行和 100 场转弯。六目标条件的 `snr=0` 是场景编号约定，各目标的实际标称强度为 −30 至 −40 dB。

## 对照方法

下列实现使用统一的八链路输入。[公共观测接口](../code/cmp_common.py)处理几何与谱值，[对照构造器](../code/cmp_shared.py)区分原适配、已知强度和借用候选的机制实验。表 II 只比较 KITE 和五种文献方法。

| 论文来源 | 代码 | 本项目中的适配 |
| --- | --- | --- |
| [Liang 与 Meyer · BP-TBD](https://arxiv.org/abs/2506.18177) | [cmp_bp.py](../code/cmp_bp.py) | 每条链路单独建字典，共用已知单位噪声方差。 |
| [胡子军等 · MeMBer-TBD](https://doi.org/10.11999/JEIT140466) | [cmp_member.py](../code/cmp_member.py) | 采用多站融合谱提名新生分量，另提供已知回波强度的配置。 |
| [Ma 等 · EPF-TBD](https://doi.org/10.1109/TCOMM.2025.3637048) | [cmp_epf.py](../code/cmp_epf.py) | 将八条收发链路作为观测通道，维护可变目标数的粒子集合。 |
| [Tonissen 与 Evans · DP-TBD](https://doi.org/10.1109/7.543865) | [cmp_dpa.py](../code/cmp_dpa.py) | 在位置与速度格点上积累各链路的距离–多普勒谱。 |
| [Grossi 等 · Plot-DP](https://doi.org/10.1109/TSP.2013.2251338) | [cmp_grossi.py](../code/cmp_grossi.py) | 采用多站谱峰生成点迹，使用位置与速度门控。 |

## 从具体场景开始

<p align="center"><a href="../docs/assets/fig10_tracks.png"><img src="../docs/assets/fig10_tracks.png" width="365" alt="六目标先后出现与消失，真实轨迹用黑线标出，估计位置为红圈"></a></p>

| 场景 | 记录 | 用途 |
| --- | --- | --- |
| 六目标生灭 | [D60 · 51](examples/dense_0_00051_kite.npz) | 论文图 10 的同场记录。图 11、12 来自 100 场汇总。 |
| 单目标 −44 dB | [S60 · 122](examples/straight_44_00122_kite.npz) · [诊断](diagnostics/straight_44_00122.json) | 封面及图 4。该例按诊断规则选取，沿真值附近路径读出的两条证据曲线只作解释。 |
| 单目标 −44 dB | [S60 · 93](examples/straight_44_00093_kite.npz) | 60 帧未报告，保留在总体分母中。 |
| 单目标 −44 dB | [S60 · 1](examples/straight_44_00001_kite.npz) · [关闭前缀回溯](examples/straight_44_00001_noreread.npz) | 可配对查看不同历史长度与对照方法的输出。 |
| 等强交会 | [X30 · 1](examples/crossk16_40_00001_kite.npz) | 两个 −40 dB 目标在第 15 与第 16 帧之间相遇。 |
| 强弱交会 | [M30 · 1](examples/mixed_42_00001_kite.npz) | −30 dB 与 −42 dB 目标相遇。 |

`truth` 的维度是帧 × 目标 × 4，状态为位置和速度，单位分别为 m 和 m/s，未存活处用 NaN。`reports` 的列为帧、标号、x、y、vx、vy、得分。对照文件存放门限前的输出，使用 [p2_common.py](../analysis/p2_common.py) 中的 `view` 和 `cap` 获取相应读出。不同方法的得分量纲不能直接互比。

## 诊断与边界

- [检查结果](diagnostics/checks.csv)中 37 项满足预设条件，R3b 未满足，5 项只描述。若干检查共享数据，不能将计数解释为一次综合检验。
- [未限报对照](diagnostics/external.csv)与[分组统计](diagnostics/table.csv)保留实验原读出。论文表 II 请以[独立重评分汇总](summary_methods.csv)为准。
- [空场](diagnostics/noise.csv)区分出现新标签的记录、标签数和报告次数。[配对差值](diagnostics/pairs.csv)与[时钟诊断](diagnostics/clocks.csv)用于解释延迟，诊断中的真值信息不参与在线判决。
- [绘图数组](../matlab/data/)按当前稿图号排列。JSON 用 `null` 表示缺失位置，MAT 文件保留 NaN。`diagnostics/fig*.csv` 沿用实验阶段的内部编号，图 4、图 8 分别读取 `fig01_idea.csv` 和 `fig03_account.csv`。
