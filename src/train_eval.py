# -*- coding: utf-8 -*-
"""Training, evaluation, and visualization utilities for BACE.

Forecast tensors have shape [batch, region, channel, time].
Evaluation metrics are pooled over all held-out forecast elements in
training-normalized signal space.
"""

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from model import BACE
from utils import ensure_dirs, save_heatmap


def forecasting_loss(Y_hat, Y_out, X_in, cfg):
    """Weighted forecast MSE with continuity, velocity, and curvature terms."""
    horizon = Y_out.shape[-1]
    # Log-spaced horizon weights range from 1 to 3.
    w = torch.logspace(0.0, math.log10(3.0), horizon,
                       device=Y_hat.device, dtype=Y_hat.dtype)
    loss_pred = ((Y_hat - Y_out).square() * w).mean()

    x_last = X_in[..., -1:]
    loss_cont = F.mse_loss(Y_hat[..., :1], x_last)

    pred_full = torch.cat((x_last, Y_hat), dim=-1)
    true_full = torch.cat((x_last, Y_out), dim=-1)
    d_pred = torch.diff(pred_full, dim=-1)
    d_true = torch.diff(true_full, dim=-1)
    loss_vel = F.mse_loss(d_pred[..., :1], d_true[..., :1])

    if horizon >= 2:
        loss_curv = F.mse_loss(torch.diff(d_pred, dim=-1),
                               torch.diff(d_true, dim=-1))
    else:
        loss_curv = Y_hat.new_zeros(())

    return (loss_pred + cfg.lambda_cont * loss_cont
            + cfg.lambda_vel * loss_vel + cfg.lambda_curv * loss_curv)


@torch.no_grad()
def validation_mse(model, loader, device):
    """Element-weighted mean squared error on validation forecasts."""
    model.eval()
    sse, count = 0.0, 0
    for X_in, Y_out, contexts in loader:
        X_in = X_in.to(device)
        Y_out = Y_out.to(device)
        contexts = contexts.to(device)
        Y_hat = model(X_in, contexts)
        sse += (Y_hat - Y_out).double().square().sum().item()
        count += Y_out.numel()
    if count == 0:
        raise ValueError('Validation loader is empty.')
    mse = sse / count
    if not math.isfinite(mse):
        raise FloatingPointError('Non-finite validation loss.')
    return mse


def train_full(model: BACE, train_loader, val_loader, cfg):
    """Train with Adam and restore the minimum-validation-MSE checkpoint."""
    out_dir = Path(cfg.out_dir)
    ensure_dirs(out_dir)
    checkpoint = out_dir / 'graphs' / 'best.pt'
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                           weight_decay=cfg.weight_decay)
    best_val = float('inf')
    patience_ref = float('inf')
    patience = 0
    train_hist, val_hist = [], []
    if cfg.num_epochs < 1 or cfg.es_patience < 1 or cfg.es_min_delta < 0:
        raise ValueError('Invalid training or early-stopping configuration.')

    for ep in range(1, cfg.num_epochs + 1):
        model.train()
        total_loss, count = 0.0, 0
        for X_in, Y_out, contexts in train_loader:
            X_in = X_in.to(cfg.device)
            Y_out = Y_out.to(cfg.device)
            contexts = contexts.to(cfg.device)

            opt.zero_grad(set_to_none=True)
            Y_hat = model(X_in, contexts)
            loss = forecasting_loss(Y_hat, Y_out, X_in, cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

            total_loss += loss.item() * X_in.shape[0]
            count += X_in.shape[0]

        train_hist.append(total_loss / max(count, 1))
        val_mse = validation_mse(model, val_loader, cfg.device)
        val_hist.append(val_mse)

        # Keep the checkpoint with the lowest validation MSE.
        if val_mse < best_val:
            best_val = val_mse
            torch.save(model.state_dict(), checkpoint)

        # Early stopping on validation MSE.
        if val_mse < patience_ref - cfg.es_min_delta:
            patience_ref = val_mse
            patience = 0
        else:
            patience += 1

        if ep == 1 or ep % 5 == 0:
            print(f'[Epoch {ep:03d}] train {train_hist[-1]:.4f} | '
                  f'val MSE {val_mse:.4f}')

        if patience >= cfg.es_patience:
            print(f'Early stopping at epoch {ep}.')
            break

    with open(out_dir / 'metrics' / 'losses.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'val_mse'])
        for i, (tr, va) in enumerate(zip(train_hist, val_hist), 1):
            writer.writerow([i, tr, va])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(train_hist, label='Training loss')
    ax.plot(val_hist, label='Validation MSE')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / 'figs' / 'loss_curves.png', dpi=300)
    plt.close(fig)

    model.load_state_dict(torch.load(checkpoint, map_location=cfg.device))
    return model


@torch.no_grad()
def eval_test(model: BACE, test_loader, cfg):
    """Held-out MSE, R^2, and Pearson correlation of the forecasts."""
    model.eval()
    preds, targets = [], []
    for X_in, Y_out, contexts in test_loader:
        Y_hat = model(X_in.to(cfg.device), contexts.to(cfg.device))
        preds.append(Y_hat.cpu().double().flatten())
        targets.append(Y_out.double().flatten())
    y_hat, y = torch.cat(preds), torch.cat(targets)

    mse = (y_hat - y).square().mean().item()
    r2 = 1.0 - mse / (y - y.mean()).square().mean().item()
    corr = torch.corrcoef(torch.stack((y_hat, y)))[0, 1].item()

    with open(Path(cfg.out_dir) / 'metrics' / 'test_metrics.txt', 'w') as f:
        f.write(f'MSE: {mse:.6f}\nR2: {r2:.6f}\nCorr: {corr:.6f}\n')

    print(f'[Test] MSE {mse:.4f} | R2 {r2:.4f} | Corr {corr:.4f}')
    return {'mse': mse, 'r2': r2, 'corr': corr}


@torch.no_grad()
def overlay_examples(model, ds, loader, cfg, region_idx=0):
    """Plot one held-out forecast per context for one region
    (channel-averaged)."""
    model.eval()
    P = cfg.num_contexts
    examples = {}
    for X_in, Y_out, contexts in loader:
        Y_hat = model(X_in.to(cfg.device), contexts.to(cfg.device)).cpu()
        for b in range(X_in.shape[0]):
            p = int(contexts[b])
            if p not in examples:
                examples[p] = (X_in[b, region_idx].mean(0).numpy(),
                               Y_out[b, region_idx].mean(0).numpy(),
                               Y_hat[b, region_idx].mean(0).numpy())
        if len(examples) == P:
            break

    names = getattr(cfg, 'contexts', [f'Context {p + 1}' for p in range(P)])
    ncols = 2
    nrows = math.ceil(P / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 3.5 * nrows),
                             squeeze=False)
    t_p = np.arange(cfg.T_in)
    t_f = np.arange(cfg.T_in, cfg.T_in + cfg.T_out)
    for p, (past, true, pred) in sorted(examples.items()):
        ax = axes[p // ncols, p % ncols]
        ax.plot(t_p, past, lw=1.0, label='Observed')
        ax.plot(t_f, true, lw=1.5, label='Ground truth')
        ax.plot(t_f, pred, lw=1.5, ls='--', label='Prediction')
        ax.set_title(names[p])
        ax.set_xlabel('Time (samples)')
        ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(Path(cfg.out_dir) / 'figs' / 'forecast_examples.png', dpi=300)
    plt.close(fig)


def save_context_adjacency_plots(model, cfg, region_labels=None):
    """Save the learned adjacencies [context, target, source] and their
    absolute-value heatmaps."""
    out_dir = Path(cfg.out_dir)
    A = model.graphs.export_eff()
    np.save(out_dir / 'graphs' / 'A_effective.npy', A)

    names = getattr(cfg, 'contexts', [f'Context {p + 1}'
                                      for p in range(A.shape[0])])
    vmax = float(np.abs(A).max())
    for p in range(A.shape[0]):
        save_heatmap(np.abs(A[p]),
                     path=str(out_dir / 'figs' / f'learned_A_context{p + 1}.png'),
                     title=f'|A| ({names[p]})', labels=region_labels,
                     vmin=0, vmax=vmax, cbar_label='Absolute edge weight')
