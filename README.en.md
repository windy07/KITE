<p align="center">
  <img src="docs/assets/header.png" width="100%" alt="KITE. In the example from Figure 4, replaying earlier evidence moves the threshold crossing from frame 44 to frame 36.">
</p>

<p align="center">
  <a href="README.md">中文</a> · <strong>English</strong>　｜　
  <a href="paper/KITE_zh.pdf">Paper (Chinese)</a> ·
  <a href="model/r14">Checkpoints</a> ·
  <a href="data/summary_methods.csv">Results</a> ·
  <a href="docs/reproduce.md">Reproduction guide</a> ·
  <a href="matlab">MATLAB plots</a>
</p>

# KITE · Multi-target track-before-detect for distributed passive radar

**Can a weak target use echoes that arrived before the search found it?** KITE buffers complex observations from eight bistatic links. Once a short-window search proposes a trajectory, the tracker reads earlier observations along that trajectory and accumulates evidence in chronological order.

In the selected −44 dB example above, the proposal arrives at frame 13. Reading from the estimated onset gives a threshold crossing at frame 36. Starting at the proposal window gives a crossing at frame 44. The [two traces](matlab/data/fig04_backtrack.json) are trajectory-conditioned diagnostics. The [paired experiment](matlab/data/fig07_history.json) measures the effect on the online tracker.

## Results at a glance

| Quantity | Observed result |
| --- | --- |
| SNR for 90% initiation within 30 frames | **−42.7 dB** for KITE and −39.3 dB for the strongest comparator, interpolated between tested SNRs |
| Mean delay at −44 dB, 200 paired trials | **31.9 → 25.7 frames** with replay, a reduction of 6.2 frames with a 95% interval of 5.2–7.3 |
| Mean position GOSPA in the six-target scenario | **9.56 m** for KITE and 40.30 m for the closest comparator across 100 trials |

<table>
  <tr>
    <td width="50%" align="center"><a href="docs/assets/fig05_pinit.png"><img width="100%" src="docs/assets/fig05_pinit.png" alt="Probability of initiation within 30 frames versus SNR"></a></td>
    <td width="50%" align="center"><a href="docs/assets/fig07_history.png"><img width="100%" src="docs/assets/fig07_history.png" alt="Cumulative probability of initiation at −44 dB for different replay horizons"></a></td>
  </tr>
  <tr>
    <td align="center">Fig. 5 · Initiation within 30 frames</td>
    <td align="center">Fig. 7 · Sensitivity to available history</td>
  </tr>
</table>

KITE has the lowest mean position GOSPA in [all 14 simulated conditions](data/summary_methods.csv) under the manuscript protocol. Each comparator uses its best mean-GOSPA configuration for each condition. Every method has the same output cap per frame, set to the maximum target count of that scenario. The five baselines are adaptations for the same simulated observations. See [protocol and data](data/README.md) for uncapped results and limitations.

## Quick start

The first command after cloning checks all five decoder checkpoints and prints Table II using only the Python standard library.

```bash
git clone https://github.com/windy07/KITE.git
cd KITE
python analysis/overview.py
```

To run one eight-frame crossing on a CPU, use **Python 3.11** and the included weights. The first run includes Numba compilation.

```bash
python -m pip install -r requirements.txt
python -B code/r14_run.py --plan small --only X8 --ids 800001:800002 --arms kite --workers 1 --out runs/demo/out
```

Open `runs/demo/out/X8/cross8_30_800001_kite.npz` with `numpy.load(..., allow_pickle=False)`. The main arrays are `truth` with dimensions (frames, targets, 4) and `reports` with columns (frame, label, x, y, vx, vy, score). [Example records](data/examples/) include a target missed throughout a 60-frame sequence.

## How the tracker works

| Component | Role |
| --- | --- |
| [Encoder](code/kite_encoder.py) | Propose trajectories from 1, 2, 4 and 8 frames using the common geometry of two transmitters and four receivers. |
| [Decoder](code/kite_decoder.py) | Revisit stored samples and predict likelihood-mixture parameters from the state before each read. |
| [Tracker](code/kite_tracker.py) | Apply a fixed statistical decision rule, subtract confirmed echoes and account for the energy still available to nearby targets. |

<details>
<summary><strong>Decoder architecture and training</strong></summary>

<p align="center"><img src="docs/assets/network.png" width="510" alt="Six inputs, two residual-connected tanh layers of width 16 and three output branches"></p>

The decoder has 528 trainable parameters including its initialization parameters. It predicts echo energies, mixture weights, a no-echo weight and a width factor. Selection across five converged runs chose seed 2 at step 950. The held-out test scores were computed after selection.

[Encoder](model/encoder.npz) · [Decoder](model/decoder.npz) · [Selection record](model/r14/choice.json) · [Training report](model/r14/training_report.json)

</details>

## Scope

The experiments simulate 2D OFDM sensing with known stations and reference waveforms. Fusion has access to complex observations for all links. The noise-only guarantee concerns **new labels** under the white-noise model. Field data, constrained links and real-time operation remain open.

At −46 dB only 75 of 200 trials initiated within 60 frames. The trajectory-conditioned diagnostic underestimated the replay gain and failed [registered check R3b](data/diagnostics/checks.csv). [Grouped results](data/diagnostics/table.csv) include interference and synchronization mismatch.

---

**Research manuscript in Chinese** · 刘晅润, [基于历史观测回溯积累的分布式外辐射源雷达多目标检测前跟踪方法](paper/KITE_zh.pdf)
