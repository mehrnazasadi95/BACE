# -*- coding: utf-8 -*-
"""
Includes:
    - Output directory management.
    - Random seed initialization.
    - Directed adjacency matrix visualization.
    - Neural forecasting trajectory visualization.
"""

import os
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt

from data_utils import set_seed


# ==============================================================
# Output directory management
# ==============================================================

def ensure_dirs(base_dir):
    """
    Create the standard experiment output directories:

        figs/     - Visualization outputs.
        graphs/   - Adjacency matrices and model checkpoints.
        metrics/  - Training and evaluation results.
    """

    for sub in ("", "figs", "graphs", "metrics"):

        os.makedirs(
            os.path.join(base_dir, sub),
            exist_ok=True,
        )


# ==============================================================
# Adjacency matrix visualization
# ==============================================================

def save_heatmap(
    M: np.ndarray,
    path: str,
    title: str = "",
    labels=None,
    vmin=None,
    vmax=None,
    cmap: str = "viridis",
    cbar_label: Optional[str] = None,
):
    """
    Save a square adjacency matrix as a heatmap.

    Matrix convention:
        Rows represent target regions.
        Columns represent source regions.
        A[i, j] represents directed influence from j to i.

    Parameters
    ----------
    M : np.ndarray
        Square matrix of shape [N, N].
    path : str
        Output figure path.
    title : str
        Figure title.
    labels : sequence, optional
        Region labels.
    vmin, vmax : float, optional
        Color scale limits.
    cmap : str
        Matplotlib color map.
    cbar_label : str, optional
        Colorbar label.
    """

    M = np.asarray(M)

    if M.ndim != 2 or M.shape[0] != M.shape[1]:

        raise ValueError(
            "Expected a square adjacency matrix."
        )

    if labels is None:

        labels = [
            f"R{i + 1}"
            for i in range(M.shape[0])
        ]

    if len(labels) != M.shape[0]:

        raise ValueError(
            "Number of labels must match matrix dimensions."
        )

    fig, ax = plt.subplots(
        figsize=(6.0, 5.0),
    )

    im = ax.imshow(
        M,
        aspect="equal",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    if cbar_label:

        cbar.set_label(
            cbar_label,
            fontsize=11,
        )

    ax.set_title(
        title,
        fontsize=12,
    )

    ax.set_xlabel(
        "Source region (from)",
        fontsize=11,
    )

    ax.set_ylabel(
        "Target region (to)",
        fontsize=11,
    )

    ticks = np.arange(len(labels))

    ax.set_xticks(ticks)
    ax.set_yticks(ticks)

    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right",
        fontsize=10,
    )

    ax.set_yticklabels(
        labels,
        fontsize=10,
    )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ==============================================================
# Forecasting trajectory visualization
# ==============================================================

def overlay_example_plot(
    past: np.ndarray,
    true: np.ndarray,
    pred: np.ndarray,
    context_name: str,
    region_name: str,
    save_to: Optional[str] = None,
    T_in: int = 100,
    T_out: int = 20,
    linewidths=(1.0, 1.5, 1.5),
):
    """
    Plot observed neural activity, ground-truth future activity,
    and predicted future activity.

    Parameters
    ----------
    past : np.ndarray
        Observed input sequence of length T_in.
    true : np.ndarray
        Ground-truth future sequence of length T_out.
    pred : np.ndarray
        Predicted future sequence of length T_out.
    context_name : str
        Behavioral context label.
    region_name : str
        Region label.
    save_to : str, optional
        Output figure path.
    T_in : int
        Input window length in samples.
    T_out : int
        Forecast horizon in samples.
    linewidths : tuple
        Line widths for observed, true, and predicted signals.
    """

    past = np.asarray(past)
    true = np.asarray(true)
    pred = np.asarray(pred)

    if past.shape != (T_in,):

        raise ValueError(
            "Observed sequence must have length T_in."
        )

    if true.shape != (T_out,) or pred.shape != (T_out,):

        raise ValueError(
            "Future sequences must have length T_out."
        )

    t_p = np.arange(T_in)
    t_f = np.arange(T_in, T_in + T_out)

    fig, ax = plt.subplots(
        figsize=(7, 3.5),
    )

    ax.plot(
        t_p,
        past,
        lw=linewidths[0],
        label="Observed",
    )

    ax.plot(
        t_f,
        true,
        lw=linewidths[1],
        label="Ground truth",
    )

    ax.plot(
        t_f,
        pred,
        lw=linewidths[2],
        linestyle="--",
        label="Prediction",
    )

    ax.axvline(
        T_in - 0.5,
        color="gray",
        linestyle=":",
        linewidth=1.0,
        alpha=0.7,
    )

    ax.set_title(
        f"{context_name} ({region_name})",
        fontsize=12,
    )

    ax.set_xlabel(
        "Time (samples)",
        fontsize=11,
    )

    ax.set_ylabel(
        "Signal (a.u.)",
        fontsize=11,
    )

    ax.grid(alpha=0.25)

    ax.legend(
        loc="best",
        frameon=False,
        fontsize=10,
    )

    fig.tight_layout()

    if save_to is not None:

        fig.savefig(
            save_to,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

    else:

        plt.show()
