# -*- coding: utf-8 -*-
"""
BACE: Stochastic non-Gaussian synthetic graph recovery.

Accompanies the NeurIPS 2026 paper:
BACE: Behavior-Adaptive Connectivity Estimation
from Multi-Region Neural Recordings.

The stochastic synthetic suite evaluates directed graph recovery
under linear dynamics with colored, non-Gaussian noise.

Data-generating dynamics:

    X_t = X_(t-1) + (-lambda * I + gamma * A_k) @ X_(t-1)
                  + mu_t

where mu_t follows an autoregressive noise process with
uniform innovations.

Each context is associated with a distinct directed
ground-truth adjacency matrix.

Ground-truth adjacency matrices are used only for evaluation,
not as supervision during BACE training.

Graph-recovery metrics:
    - F1@k_row, with two planted incoming edges per target.
    - Pearson correlation between absolute learned and
      ground-truth off-diagonal adjacency weights.
"""

import numpy as np

from config import SynthStochasticConfig as Config
from model import BACE

from data_utils import (
    make_gt_graphs_stochastic,
    simulate_stochastic_trials,
    SlidingForecastDataset,
    split_by_trials,
    compute_channel_stats,
    apply_channel_norm,
    context_corr_init_from_ds,
    make_loaders_from_trials,
    evaluate_graph_recovery,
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
    # 1. Generate ground-truth adjacency matrices
    # ----------------------------------------------------------

    print("Generating stochastic synthetic graphs...")

    A_gt, B_gt = make_gt_graphs_stochastic(cfg)

    np.save(
        cfg.out_dir / "graphs" / "A_gt.npy",
        A_gt,
    )

    np.save(
        cfg.out_dir / "graphs" / "B_gt.npy",
        B_gt,
    )

    # ----------------------------------------------------------
    # 2. Generate synthetic time series
    # ----------------------------------------------------------

    print("Simulating stochastic non-Gaussian trials...")

    data, labels = simulate_stochastic_trials(
        cfg,
        A_gt,
    )

    # Add the single-channel dimension.
    # Shape: [trial, node, channel, time]
    data = data[:, :, None, :]

    print("Data shape:", data.shape)
    print("Labels shape:", labels.shape)
    print("Trials per context:", cfg.trials_per_context)

    # ----------------------------------------------------------
    # 3. Trial-level train / validation / test split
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

    np.savez(
        cfg.out_dir / "metrics" / "trial_splits.npz",
        train_ids=np.asarray(train_ids),
        val_ids=np.asarray(val_ids),
        test_ids=np.asarray(test_ids),
    )

    # ----------------------------------------------------------
    # 4. Training-only normalization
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

    np.savez(
        cfg.out_dir / "metrics" / "normalization.npz",
        mean=ch_mean,
        std=ch_std,
    )

    # ----------------------------------------------------------
    # 5. Sliding forecasting windows and data loaders
    # ----------------------------------------------------------

    ds = SlidingForecastDataset(
        data_z,
        labels,
        N=cfg.num_nodes,
        C=1,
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
    # 6. Initialize BACE
    # ----------------------------------------------------------

    model = BACE(
        N=cfg.num_nodes,
        C=1,
        cfg=cfg,
    ).to(cfg.device)

    # Initialize context-specific adjacency matrices using
    # Pearson correlations computed on training trials only.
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
    # 7. Train BACE and evaluate forecasting performance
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
    # 8. Evaluate directed graph recovery
    # ----------------------------------------------------------

    A_learned = model.graphs.export_eff()

    np.save(
        cfg.out_dir / "graphs" / "A_effective.npy",
        A_learned,
    )

    metrics = evaluate_graph_recovery(
        A_learned,
        A_gt,
        B_gt=B_gt,
    )

    mean_corr = np.mean(metrics["corr"])
    mean_f1 = np.mean(metrics["f1"])

    print("\nGraph-recovery results:")

    for p in range(cfg.num_contexts):

        print(
            f"Context {p + 1}: "
            f"Corr = {metrics['corr'][p]:.3f} | "
            f"F1@2 = {metrics['f1'][p]:.3f}"
        )

    print(f"\nMean correlation: {mean_corr:.3f}")
    print(f"Mean F1@2: {mean_f1:.3f}")

    # Save context-level and aggregate recovery metrics.
    np.savez(
        cfg.out_dir / "metrics" / "recovery_metrics.npz",
        corr=metrics["corr"],
        f1=metrics["f1"],
        mean_corr=mean_corr,
        mean_f1=mean_f1,
    )

    with open(
        cfg.out_dir / "metrics" / "pattern_recovery.txt",
        "w",
        encoding="utf-8",
    ) as f:

        for p in range(cfg.num_contexts):

            f.write(
                f"Context {p + 1}: "
                f"Corr = {metrics['corr'][p]:.3f}, "
                f"F1@2 = {metrics['f1'][p]:.3f}\n"
            )

        f.write(f"\nMean correlation: {mean_corr:.3f}\n")
        f.write(f"Mean F1@2: {mean_f1:.3f}\n")

    # ----------------------------------------------------------
    # 9. Visualize forecasts and learned adjacency matrices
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
    )

    print("\nResults saved to:", cfg.out_dir)


if __name__ == "__main__":
    main()
