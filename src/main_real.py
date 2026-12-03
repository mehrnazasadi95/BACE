# -*- coding: utf-8 -*-
"""
BACE: Human intracranial LFP forecasting.


This script trains BACE on preprocessed multi-region neural
recordings and estimates context-specific directed predictive
connectivity matrices.

Expected input
--------------
An HDF5-compatible MATLAB (.mat) file containing:

    neuralDataAllcontexts_reordered

with shape:

    [context, trial, channel, time]

For the human LFP experiments reported in the paper:
    - Four behavioral contexts: Wait, React, Reach, Return.
    - 80 retained channels per participant.
    - 8 or 10 anatomical regions.
    - 400 samples per context window.
    - Sampling frequency of 1 kHz.

The input recordings must already be preprocessed, including
1-50 Hz band-pass filtering, common-average referencing,
downsampling, artifact rejection, and regional channel ordering.

"""

import numpy as np
import h5py

from config import RealDataConfig as Config
from model import BACE

from data_utils import (
    SlidingForecastDataset,
    split_by_trials,
    compute_channel_stats,
    apply_channel_norm,
    context_corr_init_from_ds,
    make_loaders_from_trials,
)

from utils import ensure_dirs, set_seed

from train_eval import (
    train_full,
    eval_test,
    overlay_examples,
    save_context_adjacency_plots,
)


# ==============================================================
# Main experimental pipeline
# ==============================================================

def main():

    cfg = Config()
    ensure_dirs(cfg.out_dir)
    set_seed(cfg.master_seed)

    print("Device:", cfg.device)

    # ----------------------------------------------------------
    # 1. Load preprocessed neural recordings
    # ----------------------------------------------------------

    print("Loading preprocessed neural recordings...")

    with h5py.File(cfg.mat_path, "r") as f:
        data = np.asarray(
            f["neuralDataAllcontexts_reordered"],
            dtype=np.float32,
        )

    # Expected shape: [context, trial, channel, time]
    if data.ndim != 4:
        raise ValueError(
            "Expected data with shape "
            "[context, trial, channel, time]."
        )

    num_contexts, num_trials, num_ch, T = data.shape

    if num_contexts != len(cfg.contexts):
        raise ValueError(
            "Number of contexts does not match the configuration."
        )

    if num_ch != cfg.num_channels_total:
        raise ValueError(
            "Number of channels does not match the configuration."
        )

    if num_ch != cfg.num_regions * cfg.chans_per_region:
        raise ValueError(
            "Channel count is inconsistent with regional dimensions."
        )

    if T != 400:
        raise ValueError(
            "Expected 400 samples per behavioral context window."
        )

    if not np.isfinite(data).all():
        raise ValueError(
            "Input data contain NaN or infinite values."
        )

    # Validate regional channel ordering.
    region_labels = list(cfg.region_to_channels.keys())

    if len(region_labels) != cfg.num_regions:
        raise ValueError(
            "Number of region labels does not match num_regions."
        )

    channel_order = []

    for channels in cfg.region_to_channels.values():

        if len(channels) != cfg.chans_per_region:
            raise ValueError(
                "Each region must contain the configured "
                "number of channels."
            )

        channel_order.extend(channels)

    if channel_order != list(range(num_ch)):
        raise ValueError(
            "Input channels must be ordered by region "
            "according to region_to_channels."
        )

    print("Input data shape:", data.shape)
    print("Regions:", cfg.num_regions)
    print("Channels per region:", cfg.chans_per_region)
    print("Trials per context:", num_trials)

    # Combine context and trial dimensions.
    data = data.reshape(
        num_contexts * num_trials,
        cfg.num_regions,
        cfg.chans_per_region,
        T,
    )

    labels = np.repeat(
        np.arange(num_contexts),
        num_trials,
    ).astype(np.int64)

    # ----------------------------------------------------------
    # 2. Trial-level train / validation / test split
    # ----------------------------------------------------------

    train_ids, val_ids, test_ids = split_by_trials(
        labels,
        seed=cfg.master_seed,
        train_frac=0.70,
        val_frac=0.15,
    )

    print(
        f"Train: {len(train_ids)} | "
        f"Validation: {len(val_ids)} | "
        f"Test: {len(test_ids)}"
    )

    # Save split indices for reproducibility.
    np.savez(
        cfg.out_dir / "metrics" / "trial_splits.npz",
        train_ids=np.asarray(train_ids),
        val_ids=np.asarray(val_ids),
        test_ids=np.asarray(test_ids),
    )

    # ----------------------------------------------------------
    # 3. Training-only channel normalization
    # ----------------------------------------------------------

    ch_mean, ch_std = compute_channel_stats(
        data,
        train_ids,
    )

    data_z = apply_channel_norm(
        data,
        ch_mean,
        ch_std,
    )

    # Save training-derived normalization parameters.
    np.savez(
        cfg.out_dir / "metrics" / "normalization.npz",
        mean=ch_mean,
        std=ch_std,
    )

    # ----------------------------------------------------------
    # 4. Sliding forecasting windows and data loaders
    # ----------------------------------------------------------

    ds = SlidingForecastDataset(
        data_z,
        labels,
        N=cfg.num_regions,
        C=cfg.chans_per_region,
        T_in=cfg.T_in,
        T_out=cfg.T_out,
        stride=cfg.stride,
    )

    train_loader, val_loader, test_loader = (
        make_loaders_from_trials(
            ds,
            train_ids,
            val_ids,
            test_ids,
            batch_size=cfg.batch_size,
            device=cfg.device,
        )
    )

    # ----------------------------------------------------------
    # 5. Initialize BACE
    # ----------------------------------------------------------

    model = BACE(
        N=cfg.num_regions,
        C=cfg.chans_per_region,
        cfg=cfg,
    ).to(cfg.device)

    # Initialize context-specific adjacencies from Pearson
    # correlations computed exclusively on training trials.
    C_list = context_corr_init_from_ds(
        ds,
        train_ids,
    )

    model.graphs.init_from_correlation(C_list)

    num_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"Trainable parameters: {num_params:,}")

    # ----------------------------------------------------------
    # 6. Train and evaluate
    # ----------------------------------------------------------

    train_full(
        model,
        train_loader,
        val_loader,
        cfg,
    )

    eval_test(
        model,
        test_loader,
        cfg,
    )

    # ----------------------------------------------------------
    # 7. Visualize forecasts and learned connectivity
    # ----------------------------------------------------------

    overlay_examples(
        model,
        ds,
        test_loader,
        cfg,
        region_idx=0,
    )

    save_context_adjacency_plots(
        model,
        cfg,
        region_labels=region_labels,
    )

    print("\nResults saved to:", cfg.out_dir)


if __name__ == "__main__":
    main()
