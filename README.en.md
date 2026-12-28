<p align="center">
  <a href="https://github.com/windy07/KITE">中文</a> · <strong>English</strong>
</p>

<p align="center">
  <img src="docs/assets/header-en.png" width="100%" alt="KITE · Multi-target track-before-detect. Two tracks cross while retaining their identities.">
</p>

<p align="center">
  <a href="paper/KITE_zh.pdf"><strong>Paper (Chinese)</strong></a> ·
  <a href="docs/reproduce.md"><strong>Reproduction guide</strong></a> ·
  <a href="model/r14"><strong>Checkpoints</strong></a> ·
  <a href="data/summary_methods.csv"><strong>Results</strong></a>
</p>

**Can a weak target use echoes that arrived before the tracker found it?** KITE stores complex observations from eight bistatic links. When a short search window reveals a possible track, KITE looks back along that path and accumulates evidence in chronological order. A track first proposed in frame 13 can still draw on earlier echoes.

> **Part 02 · KITE** builds on the signal-level fusion in [FOLD · Detection and direct localization](https://github.com/windy07/FOLD/blob/main/README.en.md). FOLD looks for a position that several links support in one frame. KITE looks for paths that the echoes support across frames. It assumes known reference waveforms and runs independently of FOLD.

<details>
<summary>Figure 3 · How the network contributes to evidence accumulation</summary>

<p align="center"><img src="docs/assets/network.png" width="510" alt="Six inputs, two residual-connected hidden layers of width 16 and three output branches"></p>

The [encoder](code/kite_encoder.py) proposes tracks using windows of 1, 2, 4 and 8 frames. Before each read, the [decoder](code/kite_decoder.py) uses six features to predict echo energies, mixture weights, a no-echo weight and a width factor. A residual connection links the two 16-unit hidden layers. The decoder has 528 trainable parameters, including its initialization parameters.

The [tracker](code/kite_tracker.py) applies a fixed prior and a statistical threshold to confirm a track. It then subtracts the confirmed echoes from the stored observations and accounts for the energy still available to nearby targets. Of five training runs, seed 2 at step 950 scored highest on the selection set.

[Network diagram](paper/fig03_network.pdf) · [Encoder weights](model/encoder.npz) · [Decoder weights](model/decoder.npz) · [Selection record](model/r14/choice.json) · [Training report](model/r14/training_report.json)

</details>

## How much earlier can a weak track start?

<table>
  <tr>
    <th width="50%">Fig. 5 · Initiation within 30 frames</th>
    <th width="50%">Fig. 7 · Available history</th>
  </tr>
  <tr>
    <td valign="top"><img src="docs/assets/fig05_pinit.png" width="100%" alt="Probability of initiation within 30 frames versus echo SNR for six methods"><br>Interpolating between tested SNRs, KITE reaches 90% initiation at <b>−42.7 dB</b>. The best of the five comparators reaches it at −39.3 dB, a difference of 3.4 dB.</td>
    <td valign="top"><img src="docs/assets/fig07_history.png" width="100%" alt="Cumulative probability of initiation at −44 dB for different amounts of history"><br>Across 200 paired trials at −44 dB, replay reduces mean delay from 31.9 to 25.7 frames. The gain is <b>6.2 frames</b>, with a 95% confidence interval of 5.2 to 7.3 frames.</td>
  </tr>
</table>

In the [single example in Fig. 4](matlab/data/fig04_backtrack.json) at −44 dB, the search first proposes the track in frame 13. Replaying the path from its estimated onset gives a threshold crossing in frame 36. Starting at the first frame of the proposal window delays that crossing to frame 44. [Track output](data/examples/straight_44_00122_kite.npz) · [Fig. 5 data](matlab/data/fig05_pinit.json) · [Fig. 7 data](matlab/data/fig07_history.json)

## What happens when six targets enter and leave?

<table>
  <tr>
    <th width="50%">Fig. 10 · One six-target run</th>
    <th width="50%">Table II · Mean over 100 runs</th>
  </tr>
  <tr>
    <td align="center" valign="middle"><a href="matlab/data/fig10_tracks.json"><img src="docs/assets/fig10_tracks.png" width="100%" alt="Black lines show true paths, red circles show estimates and black squares mark starting positions."></a><br><sub>Black lines show true paths, red circles show estimates and black squares mark starting positions.</sub></td>
    <td align="center" valign="middle">
      <table>
        <tr><th>Method</th><th>GOSPA (m)</th></tr>
        <tr><td><b>KITE</b></td><td align="right"><b>9.56</b></td></tr>
        <tr><td>BP-TBD</td><td align="right">40.30</td></tr>
        <tr><td>EPF-TBD</td><td align="right">47.19</td></tr>
        <tr><td>Plot-DP</td><td align="right">76.50</td></tr>
        <tr><td>MeMBer-TBD</td><td align="right">79.04</td></tr>
        <tr><td>DP-TBD</td><td align="right">88.18</td></tr>
      </table>
      <sub>60 frames per run. Target SNRs range from −40 to −30 dB.</sub>
    </td>
  </tr>
</table>

Position GOSPA accounts for localization error, misses and false reports. Lower is better. KITE has the lowest mean in [all 14 simulated conditions in Table II](data/summary_methods.csv). Each method sees the same eight links and can report up to the maximum number of targets in the scenario per frame. For each condition, the comparison uses the configuration with the lowest mean GOSPA on the evaluation trials for each baseline. The [data guide](data/README.md) describes the adaptations and uncapped results.

## Run the examples

From the repository root, run the first command to print Table II and verify the five training checkpoints and deployment weights using only the Python standard library. The next two commands run two eight-frame crossings on a CPU with Python 3.11 and the supplied weights. The first run includes Numba compilation.

```bash
python analysis/overview.py
python -m pip install -r requirements.txt
python -B code/r14_run.py --plan small --only X8 --out runs/demo/out
```

The tracker writes to `runs/demo/out/X8/`. You can also open the [six-target example](data/examples/dense_0_00051_kite.npz) or the [missed target](data/examples/straight_44_00093_kite.npz) with `numpy.load(..., allow_pickle=False)`. The `truth` array has dimensions (frames, targets, 4). Each row in `reports` contains the frame, label, x, y, vx, vy and score.

| What to inspect | Files |
| --- | --- |
| Track proposals, replay and confirmation | [Encoder](code/kite_encoder.py) · [Decoder](code/kite_decoder.py) · [Tracker](code/kite_tracker.py) |
| Training and model selection | [Training script](code/r14_train.py) · [Logs and checkpoints](model/r14) |
| Comparisons on the same observations | [Reproduction guide](docs/reproduce.md) · [Trial records](data/scenes.csv.gz) · [Independent scoring](data/rescored_scenes.csv.gz) |
| Regenerate 11 data figures in MATLAB | [Export script](matlab/export_all_figures.m) · [MAT and JSON data](matlab/data) |

## Scope

The 2D OFDM simulation assumes known reference waveforms and known locations for two transmitters and four receivers. The fusion center sees complex observations from all eight links. The bound on new labels in noise-only scenes relies on the white-noise model. Field data, communication constraints and real-time operation still need validation.

At −46 dB, only 75 of 200 trials initiated within 60 frames. The diagnostic underestimated the gain from replay and failed [registered check R3b](data/diagnostics/checks.csv). [Grouped results](data/diagnostics/table.csv) include clutter, synchronization errors and maneuvers. The detailed guides, figure labels and paper are in Chinese.

## Citation

刘晅润. [基于历史观测回溯积累的分布式外辐射源雷达多目标检测前跟踪方法](paper/KITE_zh.pdf). Xidian University, December 2026. Research manuscript in Chinese.

When using these simulations or models, specify the repository revision and the checkpoint you used. [Download ZIP](https://github.com/windy07/KITE/archive/refs/heads/main.zip) · [Citation metadata](CITATION.cff)
