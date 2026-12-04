# -*- coding: utf-8 -*-
"""BACE: Behavior-Adaptive Connectivity Estimation from Multi-Region
Neural Recordings (NeurIPS 2026).

Input: [B, N, C, T_in].
Output: [B, N, C, T_out]. Adjacency rows are targets and columns
are sources. All regions within an experiment have the same C.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PerRegionGRU(nn.Module):
    """Independent regional GRUs with shared feature-wise LayerNorm."""

    def __init__(self, N, C, d_hidden):
        super().__init__()
        self.N = N
        self.grus = nn.ModuleList(
            nn.GRU(C, d_hidden, batch_first=False) for _ in range(N)
        )
        self.ln = nn.LayerNorm(d_hidden)

    def forward(self, x):
        outputs = []
        for i, gru in enumerate(self.grus):
            h, _ = gru(x[:, i].permute(2, 0, 1))
            outputs.append(self.ln(h).permute(1, 0, 2))
        return torch.stack(outputs, dim=1)


class TimePositional(nn.Module):
    """Learned linear projection of relative input time, followed by tanh."""

    def __init__(self, d_time, T_in):
        super().__init__()
        self.emb = nn.Linear(1, d_time)
        self.T_in = T_in

    def forward(self, B, T, device=None):
        t = torch.linspace(0., 1., T, device=device,
                           dtype=self.emb.weight.dtype).reshape(1, T, 1)
        return torch.tanh(self.emb(t)).expand(B, -1, -1)


class contextGraphs(nn.Module):
    """Signed, zero-diagonal, row-L1-normalized directed graphs."""

    def __init__(self, N, P, eps=1e-6):
        super().__init__()
        if N < 2 or P < 1:
            raise ValueError('Expected at least two nodes and one graph.')
        self.N, self.P, self.eps = N, P, eps
        self.S = nn.Parameter(torch.zeros(P, N, N))
        self.register_buffer('I', torch.eye(N))

    def _row_norm_l1_signed(self, S):
        S = S * (1.0 - self.I)
        denom = S.abs().sum(dim=-1, keepdim=True)
        return S / denom.clamp_min(self.eps)

    def forward(self, contexts):
        return self._row_norm_l1_signed(self.S)[contexts]

    @torch.no_grad()
    def export_pattern(self):
        return self._row_norm_l1_signed(self.S).cpu().numpy()

    def export_eff(self):
        """Compatibility alias: no separate row gains are used."""
        return self.export_pattern()

    @torch.no_grad()
    def init_from_correlation(self, C_list):
        """Initialize from correlations estimated on training trials only."""
        M = torch.stack([
            torch.as_tensor(c, dtype=self.S.dtype, device=self.S.device)
            for c in C_list
        ])
        if M.shape != self.S.shape or not torch.isfinite(M).all():
            raise ValueError('Invalid correlation matrices.')
        self.S.copy_(self._row_norm_l1_signed(M))


class GraphProjector(nn.Module):
    """Shared self and neighbor maps; adjacency routes source features."""

    def __init__(self, d_in, d_out, use_graph=True):
        super().__init__()
        self.W_self = nn.Linear(d_in, d_out, bias=False)
        self.W_neigh = (nn.Linear(d_in, d_out, bias=False)
                        if use_graph else None)
