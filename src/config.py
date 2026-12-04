# -*- coding: utf-8 -*-
"""
Configuration settings for BACE:
Behavior-Adaptive Connectivity Estimation
from Multi-Region Neural Recordings (NeurIPS 2026).

Supported experimental pipelines:
    - Human intracranial LFP recordings.
    - Structured synthetic dataset.
    - Stochastic non-Gaussian synthetic dataset.
"""

import torch
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ==============================================================
# Shared configuration
# ==============================================================

@dataclass
class BaseConfig:
    """Shared model and training configuration."""

    # Training and optimization
    batch_size: int = 64
    num_epochs: int = 200
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Model dimensions
    d_hidden: int = 64
    d_timectx: int = 8
    d_proj: int = 32
    alpha_g: float = 0.3          # graph-feedback strength
    num_contexts: int = 4         # one adjacency matrix per context

    # Temporal windowing (samples)
    T_in: int = 100
    T_out: int = 20
    stride: int = 20

    # Temporal regularization
    lambda_cont: float = 0.0
    lambda_vel: float = 1.0
    lambda_curv: float = 0.6

    # Reproducibility and early stopping
    master_seed: int = 0
    es_patience: int = 10
    es_min_delta: float = 1e-4


# ==============================================================
# Human intracranial LFP dataset
# ==============================================================

@dataclass
class RealDataConfig(BaseConfig):
    """
    Configuration for preprocessed multi-region neural recordings.

    Expected data shape:
        [context, trial, channel, time]

    Behavioral contexts:
        0 = Wait
        1 = React
        2 = Reach
        3 = Return

    Participant-specific recording dimensions:

        Participant   Regions   Channels/region   Trials/context
        P1            8         10                326
        P2            10        8                 329
        P3            10        8                 398

    All participants have 80 retained channels.

    The default configuration corresponds to P1.
    Input channels must be ordered by region.

    Raw clinical recordings are not included in this repository.
    """

    # Input and output paths
    mat_path: str = "path/to/private_neural_data.mat"
    out_dir: Path = Path("./out/real")

    # Recording dimensions
    num_trials_per_context: int = 326
    num_channels_total: int = 80
    num_regions: int = 8
    chans_per_region: int = 10

    # Behavioral contexts
    contexts: Tuple[str, ...] = (
        "Wait",
        "React",
        "Reach",
        "Return",
    )

    # Regional channel organization
    region_to_channels: Optional[Dict[str, List[int]]] = None

    def __post_init__(self):
        if self.region_to_channels is None:
            self.region_to_channels = {
                "GPi1_L": list(range(0, 10)),
                "GPi1_R": list(range(10, 20)),
                "GPi2_L": list(range(20, 30)),
                "GPi2_R": list(range(30, 40)),
                "VIM_L":  list(range(40, 50)),
                "VIM_R":  list(range(50, 60)),
                "STN_L":  list(range(60, 70)),
                "STN_R":  list(range(70, 80)),
            }


# ==============================================================
# Structured synthetic dataset
# ==============================================================

@dataclass
class SynthStructuredConfig(BaseConfig):
    """
    Structured synthetic graph-recovery experiment.

    Data-generating dynamics:

        x(t+1) = rho * x(t) + gamma * A_k @ x(t) + epsilon(t)

    where epsilon(t) is Gaussian noise.

    Each context-specific graph contains two incoming edges
    per target node and no self-connections.

    Ground-truth adjacency matrices are used only for evaluation.
    """

    out_dir: Path = Path("./out/synthetic_structured")

    # Dataset dimensions
    num_nodes: int = 8
    trials_per_context: int = 326
    seq_len: int = 400

    # Data-generating dynamics
    rho: float = 0.70
    gamma: float = 0.25
    sig_noise: float = 0.02

    # Temporal regularization
    lambda_cont: float = 0.08
    lambda_vel: float = 1.0
    lambda_curv: float = 0.6

    # Early stopping
    es_patience: int = 100


# ==============================================================
# Stochastic non-Gaussian synthetic dataset
# ==============================================================

@dataclass
class SynthStochasticConfig(BaseConfig):
    """
    Stochastic non-Gaussian graph-recovery experiment.

    Data-generating dynamics:

        x(t+1) = x(t) + (-lambda * I + gamma * A_k) @ x(t)
                 + mu(t)

    The noise term mu(t) is an autoregressive process driven by
    uniform innovations, making it colored and non-Gaussian.

    Ground-truth adjacency matrices are used only for evaluation.
    """

    out_dir: Path = Path("./out/synthetic_stochastic")

    # Dataset dimensions
    num_nodes: int = 8
    trials_per_context: int = 326
    seq_len: int = 400

    # Data-generating dynamics
    leak_sim: float = 0.30
    gamma_sim: float = 0.25
    noise_scale: float = 0.5      # innovations ~ U(-noise_scale, noise_scale)
    noise_ar: float = 0.95
    spectral_radius: float = 0.9

    # Temporal regularization
    lambda_cont: float = 0.08
    lambda_vel: float = 0.10
    lambda_curv: float = 0.05
