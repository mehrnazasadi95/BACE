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
from torch.nn.utils import spectral_norm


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
        """Row-normalized adjacency matrices, shape [P, N, N]."""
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
    """Z_i = W_self H_i + sum_j A_ij W_neigh H_j, followed by LeakyReLU.

    W_self and W_neigh are shared across node pairs and contexts; the
    adjacency supplies the source-target and context-specific routing.
    """

    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_self = nn.Linear(d_in, d_out, bias=False)
        self.W_neigh = spectral_norm(nn.Linear(d_in, d_out, bias=False))

    def forward(self, H, A):
        Z = self.W_self(H) + torch.einsum('bij,bjtd->bitd', A, self.W_neigh(H))
        return F.leaky_relu(Z, 0.1)


class ARHead(nn.Module):
    """Autoregressive forecasting head.

    At each forecast step the previous prediction is refined through graph
    feedback, each node attends over its own memory, the decoder state is
    updated, and a linear readout gives a channel-space residual.
    """

    def __init__(self, d, C, T_out, alpha_g, attn_dropout=0.1):
        super().__init__()
        self.C, self.T_out, self.alpha_g = C, T_out, alpha_g
        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, d, bias=False)
        self.W_v = nn.Linear(d, d, bias=False)
        self.log_beta = nn.Parameter(torch.tensor(-0.5 * math.log(d)))
        self.attn_drop = nn.Dropout(attn_dropout)
        self.dec = nn.GRUCell(d + C, d)
        self.W_out = nn.Linear(d, C)

    def forward(self, Z, x_last, A):
        B, N, T, d = Z.shape
        M = Z.reshape(B * N, T, d)
        K, V = self.W_k(M), self.W_v(M)
        beta = self.log_beta.exp()

        s = M[:, -1]            # initial decoder state
        y = x_last              # Y_hat_0 = X_last, [B, N, C]
        outputs = []
        for _ in range(self.T_out):
            # Graph feedback on the previous prediction.
            y_ref = y + self.alpha_g * torch.einsum('bij,bjc->bic', A, y)

            # Temporal attention within each node.
            q = self.W_q(s)
            a = torch.softmax(beta * torch.bmm(K, q.unsqueeze(-1)).squeeze(-1),
                              dim=-1)
            c = torch.bmm(self.attn_drop(a).unsqueeze(1), V).squeeze(1)

            # Decoder update and channel-space residual.
            s = self.dec(torch.cat((c, y_ref.reshape(B * N, self.C)), dim=-1), s)
            y = y + self.W_out(s).reshape(B, N, self.C)
            outputs.append(y)
        return torch.stack(outputs, dim=-1)


class BACE(nn.Module):
    """Regional encoders, context-specific graphs, graph projector, and
    autoregressive forecasting head. Only the adjacency depends on the
    behavioral context; all other parameters are shared.
    """

    def __init__(self, N, C, cfg):
        super().__init__()
        self.N, self.C = N, C
        self.enc = PerRegionGRU(N, C, cfg.d_hidden)
        self.tpos = TimePositional(cfg.d_timectx, cfg.T_in)
        self.graphs = contextGraphs(N, cfg.num_contexts)
        self.proj = GraphProjector(cfg.d_hidden + cfg.d_timectx, cfg.d_proj)
        self.head = ARHead(cfg.d_proj, C, cfg.T_out, cfg.alpha_g)

    def forward(self, X_in, contexts):
        B, N, C, T = X_in.shape
        H = self.enc(X_in)
        u = self.tpos(B, T, device=X_in.device)
        H = torch.cat((H, u.unsqueeze(1).expand(-1, N, -1, -1)), dim=-1)
        A = self.graphs(contexts)
        Z = self.proj(H, A)
        return self.head(Z, X_in[..., -1], A)
