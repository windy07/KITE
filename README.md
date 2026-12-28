<p align="center">
  <strong>中文</strong> · <a href="README.en.md">English</a>
</p>

<p align="center">
  <img src="docs/assets/header-zh.png" width="100%" alt="KITE · 多目标检测前跟踪。两条航迹相交后各自延续。">
</p>

<p align="center">
  <a href="paper/KITE_zh.pdf"><strong>中文论文</strong></a> ·
  <a href="docs/reproduce.md"><strong>复现指南</strong></a> ·
  <a href="model/r14"><strong>训练权重</strong></a> ·
  <a href="data/summary_methods.csv"><strong>对照结果</strong></a>
</p>

**等到弱目标第一次进入候选列表，之前的回波还能用吗？** KITE 在融合中心保存八条收发链路的复数观测。一旦发现候选航迹，跟踪器就沿它可能走过的路径回读历史，按时间顺序积累证据。即使到第 13 帧才找到线索，也能用上更早的回波。

> **系列 02　KITE** 延续了[第一篇 FOLD · 目标检测与直接定位](https://github.com/windy07/FOLD)的信号级融合思路。FOLD 在一帧里寻找多条链路共同支持的位置，KITE 在多帧里寻找持续得到回波支持的航迹。本篇假设参考波形已知，可独立运行。

<details>
<summary>展开图 3，查看网络怎样参与证据积累</summary>

<p align="center"><img src="docs/assets/network.png" width="510" alt="六维输入、两个 16 单元隐层、残差连接和三组输出分支"></p>

[编码器](code/kite_encoder.py)用 1、2、4、8 帧的观测提出候选航迹。[解码器](code/kite_decoder.py)在每次读取前，用六维特征预测回波能量、混合权重、无回波权重和宽度因子。两个 16 单元隐层通过残差连接传递信息。含初始化参数在内，解码器共有 528 个可训练参数。

[跟踪器](code/kite_tracker.py)依据预先给定的先验和统计门限确认航迹，再从历史观测中扣除已经解释的回波，计算邻近目标还能利用的能量份额。五个训练种子中，选择集得分最高的是种子 2 的第 950 步。

[网络结构图](paper/fig03_network.pdf) · [编码器权重](model/encoder.npz) · [解码器权重](model/decoder.npz) · [模型选择](model/r14/choice.json) · [训练记录](model/r14/training_report.json)

</details>

## 回读历史，能让弱目标提前多久起始？

<table>
  <tr>
    <th width="50%">图 5　30 帧内的起始概率</th>
    <th width="50%">图 7　可回读的历史长度</th>
  </tr>
  <tr>
    <td valign="top"><img src="docs/assets/fig05_pinit.png" width="100%" alt="六种方法在不同回波信噪比下的 30 帧内起始概率"><br>经插值，起始概率达到 90% 时，KITE 需要 <b>−42.7 dB</b> 的回波信噪比。五种对照中最低为 −39.3 dB，相差 3.4 dB。</td>
    <td valign="top"><img src="docs/assets/fig07_history.png" width="100%" alt="−44 dB 下，随可用历史长度变化的累积起始概率"><br>−44 dB 下的 200 场配对试验中，回溯使平均起始延迟从 31.9 帧降至 25.7 帧，提前 <b>6.2 帧</b>，95% 置信区间为 5.2 至 7.3 帧。</td>
  </tr>
</table>

以[图 4 的单场记录](matlab/data/fig04_backtrack.json)为例，−44 dB 下第 13 帧首次出现候选。沿这条路径回溯到估计的目标出现时刻，证据在第 36 帧越过门限。只从提名窗首帧开始积累，则要等到第 44 帧。[查看该场输出](data/examples/straight_44_00122_kite.npz) · [图 5 数据](matlab/data/fig05_pinit.json) · [图 7 数据](matlab/data/fig07_history.json)

## 六个目标先后出现和消失时，跟踪误差有多大？

<table>
  <tr>
    <th width="50%">图 10　单场六目标航迹</th>
    <th width="50%">表 II　100 场的平均位置 GOSPA</th>
  </tr>
  <tr>
    <td align="center" valign="middle"><a href="matlab/data/fig10_tracks.json"><img src="docs/assets/fig10_tracks.png" width="100%" alt="黑线为真实航迹，红圈为估计位置，黑方块为起点。"></a><br><sub>黑线为真实航迹，红圈为估计位置，黑方块为起点。</sub></td>
    <td align="center" valign="middle">
      <table>
        <tr><th>方法</th><th>GOSPA (m)</th></tr>
        <tr><td><b>KITE</b></td><td align="right"><b>9.56</b></td></tr>
        <tr><td>BP-TBD</td><td align="right">40.30</td></tr>
        <tr><td>EPF-TBD</td><td align="right">47.19</td></tr>
        <tr><td>Plot-DP</td><td align="right">76.50</td></tr>
        <tr><td>MeMBer-TBD</td><td align="right">79.04</td></tr>
        <tr><td>DP-TBD</td><td align="right">88.18</td></tr>
      </table>
      <sub>每场 60 帧，各目标标称信噪比为 −40 至 −30 dB。</sub>
    </td>
  </tr>
</table>

位置 GOSPA 同时计入位置偏差、漏报和多报，越小越好。KITE 在[表 II 的 14 个仿真条件](data/summary_methods.csv)下均取得最低平均值。各方法处理相同的八链路观测，每帧报告数上限均为该场景的最大目标数。对照方法在每个条件中按评测结果选取平均 GOSPA 最小的配置。各方法的适配和不限报结果见[数据说明](data/README.md)。

## 下载后先跑什么

在仓库根目录运行第一条命令，即可用 Python 标准库查看表 II，并校验五组训练检查点和部署权重。后两条命令用 Python 3.11 和随附权重在 CPU 上运行两场 8 帧双目标交会。首次运行包含 Numba 编译时间。

```bash
python analysis/overview.py
python -m pip install -r requirements.txt
python -B code/r14_run.py --plan small --only X8 --out runs/demo/out
```

结果保存在 `runs/demo/out/X8/`。已有的[六目标样例](data/examples/dense_0_00051_kite.npz)和[整场漏检样例](data/examples/straight_44_00093_kite.npz)可直接读取。

| 想核对的内容 | 入口 |
| --- | --- |
| 提出候选、回读历史和确认航迹 | [编码器](code/kite_encoder.py) · [解码器](code/kite_decoder.py) · [跟踪器](code/kite_tracker.py) |
| 训练、权重与模型选择 | [训练入口](code/r14_train.py) · [训练记录与检查点](model/r14) |
| 同场比较与完整实验 | [复现指南](docs/reproduce.md) · [逐场数据](data/scenes.csv.gz) · [独立重评分](data/rescored_scenes.csv.gz) |
| 重绘 11 幅论文数据图 | [MATLAB 脚本](matlab/export_all_figures.m) · [MAT 与 JSON](matlab/data) |

## 适用范围

本篇采用二维 OFDM 仿真，假设两个外辐射源与四个接收站的站址及参考波形已知，融合中心可以访问所有链路的复数观测。空场新标签数的理论约束依赖白噪声模型。实测背景、受限通信和实时部署仍需验证。

−46 dB 时，200 场里仅 75 场在 60 帧内起始。事前估算低估了回溯带来的延迟改善，登记检查 [R3b](data/diagnostics/checks.csv) 未通过。强杂波、同步偏差与机动条件见[完整分组表](data/diagnostics/table.csv)。

## 引用

刘晅润．[基于历史观测回溯积累的分布式外辐射源雷达多目标检测前跟踪方法](paper/KITE_zh.pdf)．西安电子科技大学，2026 年 12 月，中文研究稿。

使用仿真数据或模型时，请注明仓库版本和所选的检查点。[下载整个项目](https://github.com/windy07/KITE/archive/refs/heads/main.zip) · [引用信息](CITATION.cff)
