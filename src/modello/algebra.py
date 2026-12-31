"""Sistemi lineari a lotti. Su GPU non si usa `torch.linalg.solve`: la fattorizzazione LU a lotti complessa di MAGMA
(magma_zgetrf_batched) va in errore di memoria (visto su Tesla T4, torch 2.14, 137 matrici 68x68)."""
from __future__ import annotations

import torch


def risolvi(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """X con A X = B, per lotti (nf, n, n) e (nf, n, m)."""
    if A.device.type == "cpu":
        return torch.linalg.solve(A, B)
    return eliminazione(A, B)


def eliminazione(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Gauss-Jordan con scelta del pivot per righe, fatto di sole operazioni elementari (derivabile e a lotti)."""
    n = A.shape[-1]
    M = torch.cat([A, B], dim=-1)
    righe = torch.arange(n, device=A.device)
    lotto = torch.arange(A.shape[0], device=A.device)
    for k in range(n):
        modulo = torch.where(righe >= k, M[:, :, k].abs(), -1.0)
        p = modulo.argmax(1)                                   # riga pivot di ogni matrice
        ordine = righe.repeat(A.shape[0], 1)
        ordine[lotto, p] = k
        ordine[:, k] = p                                       # scambia le righe k e p
        M = torch.gather(M, 1, ordine[:, :, None].expand(-1, -1, M.shape[-1]))
        riga = M[:, k:k + 1, :] / M[:, k:k + 1, k:k + 1]
        M = torch.where((righe == k)[None, :, None], riga, M - M[:, :, k:k + 1] * riga)
    return M[:, :, n:]
