"""Dalla regione agli elettrodi: leadfield, guadagno unico, fondo di misura, riferimento medio.

    S_eeg(f) = g^2 L S_x(f) L^T + fondo * (I - 11^T / n_canali)
"""
from __future__ import annotations

import torch


def osserva(Sx: torch.Tensor, log_guadagno2, log_fondo):
    """Sx (nf, nc, nc) ai sensori con guadagno 1 -> (log PSD (nf, nc), coerenza complessa (nf, nc, nc))."""
    nc = Sx.shape[-1]
    P = torch.eye(nc, dtype=Sx.real.dtype, device=Sx.device) - 1.0 / nc
    T = torch.exp(log_guadagno2) * Sx + torch.exp(log_fondo) * P
    d = torch.diagonal(T, dim1=1, dim2=2).real.clamp_min(1e-300)
    return torch.log(d), T / torch.sqrt(d[:, :, None] * d[:, None, :])
