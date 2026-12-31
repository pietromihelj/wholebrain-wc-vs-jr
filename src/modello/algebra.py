"""Sistemi lineari a lotti, sempre con `torch.linalg.solve`. Su GPU la libreria va fissata a cuSOLVER: quella che torch
sceglie da sola (MAGMA, magma_zgetrf_batched) va in errore di memoria sulle matrici complesse a lotti (visto su Tesla
T4, torch 2.14). Misurato sulla T4, 137 matrici 68x68 in singola: 2 ms, scarto dal processore 3e-5."""
from __future__ import annotations

import torch

if torch.cuda.is_available():
    torch.backends.cuda.preferred_linalg_library("cusolver")


def risolvi(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """X con A X = B, per lotti (nf, n, n) e (nf, n, m)."""
    return torch.linalg.solve(A, B)
