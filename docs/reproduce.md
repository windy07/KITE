[中文首页](../README.md) · [English](../README.en.md) · [中文论文](../paper/KITE_zh.pdf) · [数据说明](../data/README.md)

# 复现实验与绘图

以下命令均从仓库根目录执行。查看已有结果、重画图稿、重跑实验和重新训练可以分别进行。所需的权重已随仓库提供。

| 目标 | 入口 | 依赖 |
| --- | --- | --- |
| 查看表 II、校验检查点 | [overview.py](../analysis/overview.py) | Python 标准库 |
| 读取已有报告、运行跟踪器 | [r14_run.py](../code/r14_run.py) | Python 3.11、NumPy、SciPy、Numba |
| 重新生成汇总与表格 | [p2_build.py](../analysis/p2_build.py) | 跟踪环境加 pandas |
| 复绘 11 幅 MATLAB 插图 | [export_all_figures.m](../matlab/export_all_figures.m) | MATLAB R2024b |
| 拟合编码器、训练解码器 | [kite_encfit.py](../code/kite_encfit.py) · [r14_train.py](../code/r14_train.py) | 编码器用跟踪环境，解码器用独立 JAX 环境 |

## 1 · 打开既有数据

```bash
python analysis/overview.py
```

这条命令读取已保存的汇总表，并用训练报告中保存的 SHA-256 校验五组解码器权重和两份部署副本。它不从观测重算指标。

使用 NumPy 读取一场六目标生灭记录。

```python
import json
import numpy as np

with np.load("data/examples/dense_0_00051_kite.npz", allow_pickle=False) as scene:
    meta = json.loads(str(scene["summary"]))
    truth = scene["truth"]
    reports = scene["reports"]

print(meta["family"], meta["i"], truth.shape, reports.shape)
```

上述样例应输出 `dense 51 (60, 6, 4) (182, 7)`。需要考察漏检时换成 `straight_44_00093_kite.npz`，该文件的报告数组有 0 行。

## 2 · 用已有权重运行

推荐新建 Python 3.11 虚拟环境后安装[跟踪依赖](../requirements.txt)。实验使用 CPU，首次运行的编译耗时和后续运行不同。

```bash
python -m pip install -r requirements.txt
python -B code/r14_run.py --plan small --only X8 --out runs/demo/out
```

默认运行两场。若只想运行第一场，可追加 `--ids 800001:800002`，上界不包含在内。运行同一命令时已有的逐场文件会被复用。改动权重或参数后，换用新的输出目录。

下面三条命令依次对应查看计划、短计划试跑和正式计划。按机器可用内存和 CPU 自行调整进程数。正式计划有 62 个实验块、52,980 项任务和 1,858,800 个处理帧，完整运行需要大量计算时间和额外存储。试跑不用于论文统计。

```bash
python -B code/r14_long.py --list
python -B code/r14_long.py --smoke --workers 2 --out runs/smoke/out
python -B code/r14_long.py --workers 4 --out runs/full/out
```

[驱动程序](../code/r14_long.py)先对 [5 个冻结场景](../model/regression_r14.npz)作回归检查，再进行标定、运行和汇总。断点续跑使用原命令。程序比较启动时记录的代码与模型摘要，不能把不同版本混入同一次运行。新的输出与仓库中的归档数据分开。

## 3 · 按中文稿口径生成图表

用已有数组绘图无需运行 Python。在仓库根目录启动 MATLAB，执行下面的命令。

```matlab
cd matlab
export_all_figures
```

脚本读取 [matlab/data](../matlab/data/)，写入 `matlab/out/` 下的 FIG、矢量 PDF 和 600 dpi PNG。使用宋体与 Times New Roman。图 2 是流程图，图 3 单独提供[网络矢量图](../paper/fig03_network.pdf)。图 11 与图 12 共用一个图例。

若需从已归档的逐场表重建论文数字、图表数组和四张结果表，执行以下命令。第二条命令还会用固定随机种子重算理想路径参照，所需时间长于查看已有结果。

```bash
python -m pip install -r analysis/requirements.txt
python analysis/p2_build.py --output build
```

输出目录为 `build/analysis/out/`、`build/matlab/data/` 和 `build/paper/`。现成的 MATLAB 脚本默认读取仓库提供的数组。要画本次重建的版本，请将 `matlab/` 下的 M 文件复制到 `build/matlab/`，再从该目录运行 `export_all_figures`。

如果已经完成第 2 节的**完整运行**，可从生成的逐帧文件独立重评分，再重建同样的表格。首次命令需要所有对照实验块。

```bash
python analysis/p2_rescore.py --run runs/full --workers 4
python analysis/p2_build.py --run runs/full --output build/full
```

## 4 · 训练与模型选择

[模型目录](../model/)中的 `encoder.npz` 和 `decoder.npz` 是默认推理权重。手设、随机和旧版解码器供消融使用。启动跟踪器不依赖 JAX。

在跟踪环境中，编码器按 1、2、4、8 帧四个尺度分别拟合。每个尺度的主样本共 120,000 个，前一半用于拟合，后一半评估。

```bash
python -c "import os; os.makedirs('runs/encoder', exist_ok=True)"
python code/kite_encfit.py runs/encoder
```

解码器的历史训练环境使用 Linux、Python 3.13.18、JAX 0.12.2、NumPy 2.5.3。在单独的 Python 3.13 环境中安装[训练依赖](../model/requirements.txt)，避免替换跟踪环境的 NumPy。参数 `--devices 2` 设置两个 XLA 主机设备。把输出指向新的目录，保留随仓库发布的权重。

```bash
python -m pip install -r model/requirements.txt
python -B code/r14_train.py --seeds 0,1,2,3,4 --devices 2 --out runs/decoder
```

训练使用大小为 256 的批次，每 50 步评价一次，每 100 步更换训练噪声库。训练、选择、测试、空场校验使用四组随机流。每个种子的最佳权重按选择集得分保留，五个已收敛种子中选择集均值最高者用于部署。测试集分数在选择记录落盘后才计算。得分衡量累积证据相对理想参照的增长，不能解释成目标检出概率。

| 种子 | 保存步数 | 选择集得分 | 留出测试得分 | 检查点 | 逐步损失 | 选择记录 |
| ---: | ---: | ---: | ---: | --- | --- | --- |
| 0 | 1000 | 0.79927 | 0.80628 | [NPZ](../model/r14/decoder_s0.npz) | [CSV](../model/r14/decoder_s0_steps.csv) | [JSONL](../model/r14/decoder_s0_evals.jsonl) |
| 1 | 900 | 0.79921 | 0.80615 | [NPZ](../model/r14/decoder_s1.npz) | [CSV](../model/r14/decoder_s1_steps.csv) | [JSONL](../model/r14/decoder_s1_evals.jsonl) |
| **2** | **950** | **0.79960** | 0.80661 | [NPZ](../model/r14/decoder_s2.npz) | [CSV](../model/r14/decoder_s2_steps.csv) | [JSONL](../model/r14/decoder_s2_evals.jsonl) |
| 3 | 750 | 0.79827 | 0.80547 | [NPZ](../model/r14/decoder_s3.npz) | [CSV](../model/r14/decoder_s3_steps.csv) | [JSONL](../model/r14/decoder_s3_evals.jsonl) |
| 4 | 800 | 0.79953 | 0.80655 | [NPZ](../model/r14/decoder_s4.npz) | [CSV](../model/r14/decoder_s4_steps.csv) | [JSONL](../model/r14/decoder_s4_evals.jsonl) |

每个种子实际训练 1,000 步，表中列出的是被保留的最佳步骤。仓库提供五个最佳参数检查点、逐步损失和评估记录，未保存每一步的优化器状态。完整参数见[训练报告](../model/r14/training_report.json)，选择规则见[选择记录](../model/r14/choice.json)。训练报告保留训练时源文件的摘要，输出路径已改为仓库相对路径。公开源码移除了注释和文档字符串，因此文件摘要会与当时的源码不同。

若要用重新训练的权重做完整消融，在一份独立工作副本中将新编码器文件放入 `model/`，将解码器训练输出放入 `model/r14/`，并用该目录的 `decoder.npz` 同步替换 `model/decoder.npz`。冻结回归参照对应本仓库的原始权重。新模型可先通过 `r14_run.py` 单独运行，不能把使用不同权重的结果当作原论文复现。
