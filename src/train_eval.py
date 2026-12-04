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
