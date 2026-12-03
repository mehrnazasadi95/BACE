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
    computed over the training input windows, retaining the original
    window-weighting convention, then diagonal-masked and row-normalized.

    Supports both:
        data[t] shape [N, T]
        data[t] shape [N, C, T]
    """
    C_list = []

    for k in range(4):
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
