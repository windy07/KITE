<p align="center">
  <img src="docs/assets/header.png" alt="KITE 分布式无源雷达检测前跟踪。图 4 的单次试验中，回溯历史观测使证据在第 36 帧越线，只从提名窗开始积累时在第 44 帧越线。" width="100%">
</p>

<p align="center">
  <strong>中文</strong> · <a href="README.en.md">English</a>　｜　
  <a href="paper/KITE_zh.pdf"><strong>论文 PDF</strong></a> ·
  <a href="model/r14">训练检查点</a> ·
  <a href="data/summary_methods.csv">结果表</a> ·
  <a href="docs/reproduce.md">复现指南</a> ·
  <a href="matlab">MATLAB 绘图</a>
</p>

# KITE · 分布式外辐射源雷达多目标检测前跟踪

**等到弱目标第一次进入候选列表，之前的回波还能用吗？** KITE 在融合中心保留各收发对的复数观测。候选航迹出现后，跟踪器沿它可能走过的路径回读历史，按时间顺序计算证据。这样，发现候选的时刻可以晚于开始积累证据的时刻。

上图取自论文图 4。−44 dB 下，第 13 帧才出现候选。回溯到目标出现时刻，证据在第 36 帧越线。若从提名窗首帧开始积累，则在第 44 帧越线。这是一次选取的诊断示例。[查看两条曲线](matlab/data/fig04_backtrack.json) · [查看同场跟踪输出](data/examples/straight_44_00122_kite.npz)

## 先看结果

| 问题 | 仿真结果 | 证据 |
| --- | --- | --- |
| 多弱的目标能在 30 帧内以 0.9 的概率起始？ | **−42.7 dB**，比五种对照中最佳值低 **3.4 dB** | [图 5 数据](matlab/data/fig05_pinit.json) |
| 历史观测能把起始提前多久？ | −44 dB 的 200 场配对试验中，平均 **31.9 → 25.7 帧**，提前 6.2 帧，95% 置信区间为 5.2 至 7.3 帧 | [图 7 数据](matlab/data/fig07_history.json) |
| 六个目标先后出现和消失时，集合误差有多大？ | 100 场、每场 60 帧，平均位置 GOSPA 为 **9.56 m**，最接近的对照为 40.30 m | [表 II 数据](data/summary_methods.csv) |

<table>
  <tr>
    <td width="50%" align="center"><a href="docs/assets/fig05_pinit.png"><img src="docs/assets/fig05_pinit.png" alt="按回波信噪比比较六种方法在 30 帧内的起始概率" width="100%"></a></td>
    <td width="50%" align="center"><a href="docs/assets/fig07_history.png"><img src="docs/assets/fig07_history.png" alt="−44 dB 下不同历史长度对应的累积起始概率" width="100%"></a></td>
  </tr>
  <tr>
    <td align="center">图 5　相同观测下的六种方法</td>
    <td align="center">图 7　可回读的历史长度对起始的影响</td>
  </tr>
</table>

论文比较了 14 个条件，KITE 的平均位置 GOSPA 在这组仿真中均为最低。五个对照均为针对同一组八链路观测的适配实现。各方法使用相同的每帧报告数上限，对照方法逐条件选取平均 GOSPA 最小的配置。完整口径和未限报的数据见[数据说明](data/README.md)。

## 快速开始

只想核对论文数字和模型时，下面三行就够了。最后一条命令只用 Python 标准库，读取表 II 和比对五个检查点，不启动仿真。

```bash
git clone https://github.com/windy07/KITE.git
cd KITE
python analysis/overview.py
```

使用 **Python 3.11** 在 CPU 上运行一场 8 帧双目标交会。权重已经随仓库提供，首次运行需要等待 Numba 编译。

```bash
python -m pip install -r requirements.txt
python -B code/r14_run.py --plan small --only X8 --ids 800001:800002 --arms kite --workers 1 --out runs/demo/out
```

结果写入 `runs/demo/out/X8/cross8_30_800001_kite.npz`。如需先看现成输出，可打开[六目标样例](data/examples/dense_0_00051_kite.npz)或[漏检样例](data/examples/straight_44_00093_kite.npz)。[读取样例、重新训练和完整实验 →](docs/reproduce.md)

## 方法与实现

| 环节 | 作用 | 源码 |
| --- | --- | --- |
| 搜索 | 在 1、2、4、8 帧的观测上对齐运动，融合 2 个外辐射源与 4 个接收站的 8 条链路，提名候选航迹 | [编码器](code/kite_encoder.py) |
| 回溯 | 沿候选航迹重读保存的复数观测，利用读取前的状态确定混合似然比参数 | [解码器](code/kite_decoder.py) |
| 确认与延续 | 按预设先验和统计门限确认航迹，扣除已解释回波，修正邻近目标可利用的剩余能量份额 | [跟踪器](code/kite_tracker.py) |

<details>
<summary><strong>展开图 3　528 个参数如何参与证据积累</strong></summary>

<p align="center"><img src="docs/assets/network.png" alt="六维输入、两个 16 单元隐层、残差连接和三组输出分支" width="510"></p>

两个 16 单元隐层通过残差连接传递信息。网络用读取前的六维特征给出回波能量、混合权重、无回波权重和宽度因子。确认门限由统计规则确定。五个种子中，选择集得分最高的检查点是种子 2 的第 950 步。

[矢量网络图](paper/fig03_network.pdf) · [编码器权重](model/encoder.npz) · [解码器权重](model/decoder.npz) · [训练与选择记录](model/r14/training_report.json)

</details>

## 适用范围

实验为二维 OFDM 仿真，假设站址与参考波形已知，融合中心可以访问各链路复数观测。白噪声下的新标签数约束有明确的模型前提。实测背景、受限通信和实时部署需要另行验证。

−46 dB 时，200 场里仅 75 场在 60 帧内起始。对回溯收益的事前诊断也低估了实测差值，登记检查 [R3b](data/diagnostics/checks.csv) 未通过。强杂波、同步偏差与机动条件可在[完整分组表](data/diagnostics/table.csv)中查看。

---

**中文研究稿** · 刘晅润，[《基于历史观测回溯积累的分布式外辐射源雷达多目标检测前跟踪方法》](paper/KITE_zh.pdf)
