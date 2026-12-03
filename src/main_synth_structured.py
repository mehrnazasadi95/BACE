# -*- coding: utf-8 -*-
"""
BACE: Structured synthetic graph recovery.

This suite consists of four regimes 𝓓₁–𝓓₄, each governed by a distinct
sparse adjacency matrix A₍φ₎ with identical row degree but shifted edge placement.
These datasets are designed to mimic the organization of the real neural data
(8 regions × 4 behavioral contexts), while having known ground-truth connectivity.

Each target node has two planted incoming edges, with
context-dependent edge placement and no self-connections.

The experiment evaluates whether BACE can recover
directed graph structure through neural forecasting.

Ground-truth adjacency matrices are used only for
evaluation, not as supervision during model training.

Graph-recovery metrics:
    - F1@k_row, with k = 2.
    - Pearson correlation between absolute learned and
      ground-truth off-diagonal adjacency weights.
"""

import numpy as np
import matplotlib.pyplot as plt

from config import SynthStructuredConfig as Config
from model import BACE

from data_utils import (
    make_gt_graphs_structured,
    simulate_structured_trials,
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
# Graph-recovery visualization
# ==============================================================

def plot_graph_recovery(A_gt, B_gt, A_learned, metrics, out_dir):
    """
    Visualize ground-truth and learned adjacency matrices.

    Rows:
        1. Ground-truth adjacency.
        2. Absolute learned adjacency.
        3. Top-k binarized learned adjacency.

    Columns:
        Synthetic contexts.

    Matrix convention:
        Rows denote target nodes.
        Columns denote source nodes.
        A[i, j] represents directed influence from j to i.
    """

    A_gt = np.abs(np.asarray(A_gt))
    B_gt = np.asarray(B_gt)
    A_learned = np.abs(np.asarray(A_learned))

    P, N, _ = A_gt.shape

    context_labels = [f"D{i + 1}" for i in range(P)]
    node_labels = [f"R{i + 1}" for i in range(N)]

    # ----------------------------------------------------------
    # Top-k binarization
    # ----------------------------------------------------------

    A_topk = np.zeros_like(B_gt, dtype=np.float32)

    for p in range(P):

        scores = A_learned[p].copy()

        # Self-edges are excluded from edge selection.
        np.fill_diagonal(scores, -np.inf)

        for i in range(N):

            k = int(B_gt[p, i].sum())

            if k > 0:

                idx = np.argsort(-scores[i])[:k]

                A_topk[p, i, idx] = 1.0

    # ----------------------------------------------------------
    # Visualization settings
    # ----------------------------------------------------------

    # Shared color scale for weighted adjacency matrices.
    vmax = max(
        float(A_gt.max()),
        float(A_learned.max()),
        1e-8,
    )

    fig, axes = plt.subplots(
        3,
        P,
        figsize=(3.0 * P, 9.0),
        sharex=True,
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )

    weighted_images = []
    binary_images = []

    # ----------------------------------------------------------
    # Draw adjacency matrices
    # ----------------------------------------------------------

    for p in range(P):

        im_gt = axes[0, p].imshow(
            A_gt[p],
            cmap="Reds",
            vmin=0,
            vmax=vmax,
            aspect="equal",
        )

        axes[0, p].set_title(
            context_labels[p],
            fontsize=12,
        )

        im_learned = axes[1, p].imshow(
            A_learned[p],
            cmap="Reds",
            vmin=0,
            vmax=vmax,
            aspect="equal",
        )

        axes[1, p].set_title(
            f"Corr = {metrics['corr'][p]:.2f}",
            fontsize=11,
        )

        im_binary = axes[2, p].imshow(
            A_topk[p],
            cmap="Reds",
            vmin=0,
            vmax=1,
            aspect="equal",
        )

        axes[2, p].set_title(
            f"F1@2 = {metrics['f1'][p]:.2f}",
            fontsize=11,
        )

        weighted_images.extend([im_gt, im_learned])
        binary_images.append(im_binary)

        for r in range(3):

            axes[r, p].set_xticks(range(N))
            axes[r, p].set_yticks(range(N))

            axes[r, p].set_xticklabels(
                node_labels,
                rotation=45,
                ha="right",
                fontsize=9,
            )

            axes[r, p].set_yticklabels(
                node_labels,
                fontsize=9,
            )

        axes[2, p].set_xlabel("Source node")

    axes[0, 0].set_ylabel(
        "Ground truth A\nTarget node"
    )

    axes[1, 0].set_ylabel(
        "Learned |A|\nTarget node"
    )

    axes[2, 0].set_ylabel(
        "Top-k binary graph\nTarget node"
    )

    # ----------------------------------------------------------
    # Colorbars
    # ----------------------------------------------------------

    fig.colorbar(
        weighted_images[0],
        ax=axes[:2, :].ravel().tolist(),
        label="Absolute edge weight",
        shrink=0.8,
    )

    fig.colorbar(
        binary_images[0],
        ax=axes[2, :].ravel().tolist(),
        label="Selected edge",
        ticks=[0, 1],
        shrink=0.8,
    )

    # ----------------------------------------------------------
    # Save figures and binary adjacency matrices
    # ----------------------------------------------------------

    for ext in ("png", "pdf"):

        fig.savefig(
            out_dir / "figs" / f"adjacency_grid.{ext}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)

    np.save(
        out_dir / "graphs" / "A_topk.npy",
        A_topk,
    )

    print("Saved adjacency recovery figures.")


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

    print("Generating structured synthetic graphs...")

    A_gt, B_gt = make_gt_graphs_structured(cfg)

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

    print("Simulating structured synthetic trials...")

    data, labels = simulate_structured_trials(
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

    # Initialize context-specific adjacency matrices from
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

    print("\nEvaluating graph recovery...")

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
    # 9. Visualize forecasts and learned connectivity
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

    plot_graph_recovery(
        A_gt,
        B_gt,
        A_learned,
        metrics,
        cfg.out_dir,
    )

    print("\nResults saved to:", cfg.out_dir)


if __name__ == "__main__":
    main()
