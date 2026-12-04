# BACE: Behavior-Adaptive Connectivity Estimation from Multi-Region Neural Recordings

Implementation of **BACE** (NeurIPS 2026).


BACE is an end-to-end framework for learning behavior-conditioned, directed, region-level
connectivity from multi-region neural recordings. It learns one directed adjacency matrix per
behavioral context and trains these graphs through a neural forecasting objective.

1. **Regional temporal encoders.** An independent GRU per region encodes that region's multichannel activity.
2. **Context-specific graph learner.** The behavioral-context label selects a learned directed adjacency `A^(k)`.
3. **Graph projector.** `A^(k)` mixes encoded regional features across regions.
4. **Autoregressive forecasting head.** Graph feedback, per-region temporal attention, and a linear readout produce channel-space residual forecasts.

The encoders, graph projector, and forecasting head are shared across contexts; only `A^(k)`
depends on the context label.

`A^(k)` is a directed *predictive* connectivity map. It should not be interpreted as anatomical
connectivity or as an interventional causal effect.

## Repository structure

```
src/
  config.py                  Model and experiment configurations
  model.py                   BACE architecture
  data_utils.py              Synthetic data generation, windowing, splitting, normalization, graph metrics
  train_eval.py              Training, evaluation, and visualization
  utils.py                   Plotting and helper functions
  main_synth_structured.py   Structured synthetic suite
  main_synth_stochastic.py   Stochastic non-Gaussian synthetic suite
  main_real.py               Multi-region neural recordings
```

## Installation

```bash
git clone https://github.com/mehrnazasadi95/BACE.git
cd BACE
pip install -r requirements.txt
```

Python 3.10 or 3.11 is recommended. Both CPU and GPU execution are supported.

## Synthetic experiments

The scripts are run from the `src/` directory. Each script generates its data, trains BACE with
the forecasting objective only, and writes results to `src/out/<experiment>/`. Ground-truth
graphs are used only for evaluation.

```bash
cd src

# Structured suite
python main_synth_structured.py

# Stochastic non-Gaussian suite
python main_synth_stochastic.py
```

Outputs of each run:

```
out/<experiment>/
  graphs/    A_gt.npy, A_effective.npy, best.pt
  metrics/   losses.csv, test_metrics.txt, graph-recovery metrics
  figs/      loss curves, forecast examples, adjacency heatmaps, recovery figure
```

## Neural recordings

The clinical recordings analyzed in the paper cannot be shared publicly due to ethical and
regulatory restrictions. `main_real.py` runs the same pipeline on any dataset stored in the
format below. For datasets with a different number of regions, channels, or behavioral
contexts, adjust `RealDataConfig` in `src/config.py`.

**Input.** An HDF5-compatible MATLAB (`.mat`) file containing the array
`neuralDataAllcontexts_reordered` with shape `[context, trial, channel, time]`:

- 4 behavioral contexts (Wait, React, Reach, Return)
- the same number of trials for every context
- channels ordered by region, with the same number of channels in every region
- 400 samples per context window (1 kHz)

Recordings should already be preprocessed.

As an example, the three datasets analyzed in the paper have the following dimensions:

| Dataset | Regions | Channels per region | Trials per context |
|---|---|---|---|
| P1 | 8  | 10 | 326 |
| P2 | 10 | 8  | 329 |
| P3 | 10 | 8  | 398 |

Set `mat_path`, `num_regions`, `chans_per_region`, and `region_to_channels` in `RealDataConfig`
(`src/config.py`), then run:

```bash
cd src
python main_real.py
```

The script splits trials 70% / 15% / 15% into training, validation, and test sets within each
context before sliding windows are generated, normalizes each channel using training trials
only, initializes the adjacencies from region-level Pearson correlations of the training trials,
trains with early stopping on validation loss, and reports MSE, R², and Pearson correlation on
held-out trials.

## Adjacency convention

`A_effective.npy` has shape `[context, N, N]`. Entry `[k, i, j]` is the directed predictive
influence of **source region j on target region i** in context `k` (rows are targets, columns
are sources). The diagonal is zero and each row has unit L1 norm, so each row gives the relative
pattern of incoming predictive influence onto a target region.

## Default settings

| Setting | Value |
|---|---|
| Input window / forecast horizon / stride | 100 / 20 / 20 samples |
| Regional GRU hidden size | 64 |
| Time-positional embedding size | 8 |
| Graph-projector and decoder size | 32 |
| Optimizer | Adam, learning rate 1e-3, weight decay 1e-4, gradient clipping 1.0 |
| Batch size / maximum epochs | 64 / 200 |
| Model selection | lowest validation loss, with early stopping |

All settings are defined in `src/config.py`.


## Citation

```bibtex
@inproceedings{asadi2026bace,
  title     = {{BACE}: Behavior-Adaptive Connectivity Estimation from Multi-Region Neural Recordings},
  author    = {Asadi, Mehrnaz and Javadzadeh, Sina and Soroushmojdehi, Rahil and
               Seyyed Mousavi, S. Alireza and Sanger, Terence D.},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Contact

Mehrnaz Asadi (Mehrnaza@uci.edu)
