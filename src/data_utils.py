# -*- coding: utf-8 -*-
"""Data utilities for BACE.

Includes:
    - Synthetic data generation (structured and stochastic
      non-Gaussian suites).
    - Sliding-window forecasting dataset.
    - Trial-level train / validation / test splitting.
    - Training-only normalization and correlation-based graph initialization.
    - Graph-recovery metrics.

Adjacency convention: A[i, j] is the directed influence of source
node j on target node i.
"""

import random
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset


# ==============================================================
#  Reproducibility
# ==============================================================

def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==============================================================
#  ----------  SYNTHETIC DATA GENERATION  ----------
# ==============================================================

# --------------------------------------------------------------
# Structured suite
# --------------------------------------------------------------

def make_gt_graphs_structured(cfg):
    """
    Generate ground-truth adjacency matrices A^(k).
    Each row connects to (i+1) and (i+ks[p]) mod N,
    where ks = [2, 3, 4, 5] across the four contexts.
    """
    N, P = cfg.num_nodes, cfg.num_contexts
    ks = [2, 3, 4, 5]                      # context-specific offsets
    A_list, B_list = [], []

    base = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        base[i, (i + 1) % N] = 1.0         # fixed forward edge

    for p in range(P):
        Aphi = base.copy()
        for i in range(N):
            Aphi[i, (i + ks[p]) % N] = 1.0
        Aphi = Aphi / Aphi.sum(axis=1, keepdims=True)
        Bphi = (Aphi > 0).astype(np.float32)
        A_list.append(Aphi)
        B_list.append(Bphi)
    return A_list, B_list



def simulate_structured_trials(cfg, A_list):
    """
    Simulate the linear process:
        x_{t+1} = ρ·x_t + γ·A·x_t + ε_t
    ε_t ~ N(0, σ² I)

    Returns:
        X : [P·trials, N, seq_len]
        labels : [P·trials]
    """
    N, P = cfg.num_nodes, cfg.num_contexts
    T = cfg.seq_len
    n_trials = cfg.trials_per_context
    ρ, γ, σ = cfg.rho, cfg.gamma, cfg.sig_noise

    all_x, all_y = [], []
    for p in range(P):
        A = A_list[p]
        for _ in range(n_trials):
            x = np.zeros((N, T), dtype=np.float32)
            x[:, 0] = np.random.randn(N) * 0.1
            for t in range(1, T):
                ε = np.random.randn(N).astype(np.float32) * σ
                x[:, t] = ρ * x[:, t-1] + γ * (A @ x[:, t-1]) + ε
            all_x.append(x)
            all_y.append(p)

    X = np.stack(all_x, axis=0)
    y = np.array(all_y, dtype=np.int64)
    return X, y


# --------------------------------------------------------------
# Stochastic non-Gaussian suite
# --------------------------------------------------------------

def make_gt_graphs_stochastic(cfg) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Generate four directed adjacency matrices for the stochastic
    non-Gaussian synthetic suite.

    Returns:
        A_list : list of weighted ground-truth adjacency matrices
        B_list : list of binary support masks for F1@k_row evaluation
    """
    N, P = cfg.num_nodes, cfg.num_contexts
    A_list, B_list = [], []

    for p in range(P):
        A = np.zeros((N, N), dtype=np.float32)

        for i in range(N):
            src_idx = np.random.choice(
                [j for j in range(N) if j != i],
                size=2,
                replace=False
            )
            A[i, src_idx] = np.random.uniform(0.4, 0.8, size=2)

        np.fill_diagonal(A, 0.0)

        eigs = np.linalg.eigvals(A)
        max_eig = np.max(np.abs(eigs))
        if max_eig > 0:
            A = A / (max_eig / cfg.spectral_radius)

        B = (np.abs(A) > 0).astype(np.float32)

        A_list.append(A.astype(np.float32))
        B_list.append(B)

    return A_list, B_list

def simulate_stochastic_trials(cfg, A_list):
    """
    Simulate non-Gaussian, colored-noise dynamics following the form:
        X_t = X_{t-1} + G(X_{t-1}, A) + μ_t,
    with   G(X, A) = (−λ I + γ A) X,
    where μ_t is autoregressive noise with uniform innovations
    (colored and non-Gaussian).

    Returns:
        X : [P * trials_per_context, N, seq_len]
        labels : [P * trials_per_context]
    """
    N, P = cfg.num_nodes, cfg.num_contexts
    T = cfg.seq_len
    n_trials = cfg.trials_per_context
    all_x, all_y = [], []

    leak = cfg.leak_sim
    gain = cfg.gamma_sim
    for p in range(P):
        A = A_list[p]
        for _ in range(n_trials):
            x = np.zeros((N, T), dtype=np.float32)
            noise_prev = np.zeros(N, dtype=np.float32)
            for t in range(1, T):
                # autoregressive colored noise
                eps = np.random.uniform(-cfg.noise_scale, cfg.noise_scale, size=N).astype(np.float32)
                noise_prev = cfg.noise_ar * noise_prev + eps
                x[:, t] = x[:, t - 1] + (-leak * x[:, t - 1] + gain * (A @ x[:, t - 1])) + noise_prev
            all_x.append(x)
            all_y.append(p)

    X = np.stack(all_x, axis=0)
    y = np.array(all_y, dtype=np.int64)
    return X, y


# ==============================================================
#  ----------  SLIDING-WINDOW DATASET  ----------
# ==============================================================

class SlidingForecastDataset(Dataset):
    """
    Dataset yielding sliding windows (X_in, Y_out) per region.
    Compatible with both real and synthetic datasets.

    X_in  : [N, C, T_in]
    Y_out : [N, C, T_out]
    context : integer context label
    """
    def __init__(self, data, labels, N: int, C: int,
                 T_in: int, T_out: int, stride: int = 20):
        super().__init__()
        self.data = data
        self.labels = labels
        self.N = N
        self.C = C
        self.T_in = T_in
        self.T_out = T_out
        self.stride = stride

        self.starts = self._compute_starts(data.shape[-1], T_in, T_out, stride)
        self.num_pairs_per_trial = len(self.starts)

    @staticmethod
    def _compute_starts(T_total, T_in, T_out, stride):
        starts = []
        last = T_total - (T_in + T_out)
        s = 0
        while s <= last:
            starts.append(s)
            s += stride
        return starts

    def __len__(self):
        return self.data.shape[0] * self.num_pairs_per_trial

    def __getitem__(self, idx):
        trial_idx = idx // self.num_pairs_per_trial
        w_idx = idx % self.num_pairs_per_trial
        s = self.starts[w_idx]
        context = int(self.labels[trial_idx])
    
        trial = self.data[trial_idx]
        # Accept [N, T] or [N, C, T].
        if trial.ndim == 2:
            trial = trial[:, None, :]  # add channel dim if missing
    
        x = trial[:, :, s:s + self.T_in]
        y = trial[:, :, s + self.T_in:s + self.T_in + self.T_out]
    
        return (
            torch.from_numpy(x).float(),
            torch.from_numpy(y).float(),
            torch.tensor(context, dtype=torch.long),
        )



# ==============================================================
#  ----------  TRAIN / VAL / TEST SPLITTING  ----------
# ==============================================================

def split_by_trials(labels: np.ndarray, seed=0, train_frac=0.7, val_frac=0.15):
    """
    Split trial indices by behavioral context while preserving balance.

    Trials are shuffled within each context before splitting.
    """
    set_seed(seed)

    train, val, test = [], [], []
    contexts = sorted(np.unique(labels).tolist())

    for context_idx in contexts:
        ids = np.where(labels == context_idx)[0].tolist()
        random.shuffle(ids)

        n = len(ids)
        n_train = int(train_frac * n)
        n_val = int(val_frac * n)

        train += ids[:n_train]
        val += ids[n_train:n_train + n_val]
        test += ids[n_train + n_val:]

    return sorted(train), sorted(val), sorted(test)

def make_loaders_from_trials(ds: Dataset, train_ids, val_ids, test_ids, batch_size=64, device="cpu"):
    """Create PyTorch DataLoaders from trial index lists."""
    pin = (device == "cuda")
    train = Subset(ds, _indices_from_trials(ds, train_ids))
    val   = Subset(ds, _indices_from_trials(ds, val_ids))
    test  = Subset(ds, _indices_from_trials(ds, test_ids))

    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=True, pin_memory=pin)
    val_loader   = DataLoader(val,   batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=pin)
    test_loader  = DataLoader(test,  batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=pin)
    return train_loader, val_loader, test_loader


def _indices_from_trials(ds: SlidingForecastDataset, trial_list: List[int]) -> List[int]:
    idxs = []
    for t in trial_list:
        for w in range(ds.num_pairs_per_trial):
            idxs.append(t * ds.num_pairs_per_trial + w)
    return idxs


# ==============================================================
#  ----------  NORMALIZATION & CORRELATION INIT  ----------
# ==============================================================

def compute_channel_stats(data: np.ndarray, train_ids: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    """
    data shape: [n_trials, N, C, T]
    Returns:
        mean : [1, N, C, 1]
        std  : [1, N, C, 1]
    """
    train = data[train_ids]             # [n_train, N, C, T]
    mu = train.mean(axis=(0, 3), keepdims=True)   # mean over trials & time
    sd = train.std(axis=(0, 3), keepdims=True) + 1e-6
    mean = mu.astype(np.float32)
    std = sd.astype(np.float32)
    return mean, std


def apply_channel_norm(data: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Z-score normalization per channel using train statistics."""
    return ((data - mean) / std).astype(np.float32)


def context_corr_init_from_ds(ds, train_trials: List[int]) -> List[np.ndarray]:
    """
    Compute per-context Pearson correlation across regions using training
    trials only.

    For each behavioral context, region-level signals are obtained by
    averaging channels within each region. The resulting correlation matrices
    initialize adjacency parameters before training. Correlations are
    computed over the training input windows, then diagonal-masked and
    row-normalized.

    Supports both:
        data[t] shape [N, T]
        data[t] shape [N, C, T]
    """
    C_list = []
    num_contexts = int(np.max(ds.labels)) + 1

    for k in range(num_contexts):
        xs = []

        for t in train_trials:
            if int(ds.labels[t]) != k:
                continue

            trial = ds.data[t]

            if trial.ndim == 2:
                trial = trial[:, None, :]

            for s in ds.starts:
                segment = trial[:, :, s:s + ds.T_in]
                region_mean = segment.mean(axis=1)
                xs.append(region_mean)

        if len(xs) == 0:
            raise ValueError(f'No training windows for context {k}.')

        Xk = np.stack(xs, axis=0)
        Xflat = Xk.transpose(1, 0, 2).reshape(ds.N, -1)

        C = np.corrcoef(Xflat)
        C = np.nan_to_num(C).astype(np.float32)
        np.fill_diagonal(C, 0.0)

        row_norm = np.abs(C).sum(axis=1, keepdims=True)
        if np.any(row_norm == 0):
            raise ValueError(f'Zero correlation row in context {k}.')
        C_list.append(C / row_norm)

    return C_list


# ==============================================================
#  ----------  GRAPH RECOVERY METRICS  ----------
# ==============================================================

def evaluate_graph_recovery(A_learned, A_gt, B_gt=None):
    """
    Evaluate adjacency recovery per context using:
        (1) Pearson corr(|A_hat|, |A_gt|)
        (2) F1@k_row where k = row degree in B_gt (if provided)

    Args:
        A_learned : list of [N×N] learned matrices
        A_gt      : list of [N×N] ground-truth matrices
        B_gt      : list of binary [N×N] masks (optional)
    """
    from scipy.stats import pearsonr
    P = len(A_gt)
    corr, f1 = [], []

    for p in range(P):
        A_true = np.abs(A_gt[p])
        A_pred = np.abs(A_learned[p])
        mask = ~np.eye(A_true.shape[0], dtype=bool)
        r, _ = pearsonr(A_true[mask].ravel(), A_pred[mask].ravel())
        corr.append(r)

        f1_p = []
        for i in range(A_true.shape[0]):
            if B_gt is not None:
                k = int(B_gt[p][i].sum())
            else:
                k = 2
            candidates = np.flatnonzero(mask[i])
            support = (np.asarray(B_gt[p][i], dtype=bool) if B_gt is not None
                       else A_true[i] > 0)
            true_edges = set(candidates[support[candidates]])
            if not 1 <= k <= len(candidates):
                raise ValueError('Invalid incoming edge count.')
            pred_top = candidates[np.argsort(-A_pred[i, candidates])[:k]]
            inter = len(true_edges & set(pred_top))
            precision = inter / k
            recall = inter / max(len(true_edges), 1)
            f1_i = 0.0 if (precision + recall == 0) else (2 * precision * recall / (precision + recall))
            f1_p.append(f1_i)
        f1.append(np.mean(f1_p))

    return {"corr": np.array(corr), "f1": np.array(f1)}
