"""Funcoes de transformacao pickle-safe usadas nos pipelines sklearn do Rende+."""
from __future__ import annotations

import numpy as np


def clip_expm1(z: np.ndarray) -> np.ndarray:
    """Inversa segura de log1p com clipping para evitar overflow numerico."""
    return np.maximum(np.expm1(np.clip(z, -2.0, 9.5)), 0.0)


def signed_log1p(X: np.ndarray) -> np.ndarray:
    """Transformacao log1p com sinal (alinha escala de features assimetricas ao alvo log1p(y))."""
    return np.sign(X) * np.log1p(np.abs(X))
