"""
Tensor-based Multi-View Restricted Kernel Machine (rho-TMV-RKM) classifiers.

This module implements:

- ``TMV_RKM``: rho-TMV-RKM from raw multi-view features (RBF kernel per view).
- ``PrecomputedTMV_RKM``: rho-TMV-RKM from precomputed per-view kernels.

Both are one-vs-rest multiclass classifiers that share their training and
prediction logic via ``_TMV_RKMBase``.

Training (dual, Eq. 13 variant) solves, for every one-vs-rest problem c,

    [ eta*M + lam*I   tau*1 ] [alpha_c]   [tau*y_c]
    [      1^T          0   ] [  b_c  ] = [   0   ]

with  M = (1 - rho) * sum_v K_v + rho * prod_v K_v  (element-wise product)
and   tau = (1 - rho) * V + rho.
The system matrix does not depend on the labels, so all classes are solved
in one call.

Two decision rules are available:

- ``"beta_sum"`` (Eq. 17, default):
      f(x) = (1/eta) * sum_k alpha_k * sum_v beta_v K_v(x, x_k) + b
  with beta_v = 1/V unless ``betas`` is given.
- ``"product"`` (Eq. 15):
      f(x) = (1/eta) * sum_k alpha_k * [(1-rho) sum_v K_v(x, x_k)
                                        + rho prod_v K_v(x, x_k)] + b
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = ["TMV_RKM", "PrecomputedTMV_RKM"]

DECISION_RULES = ("beta_sum", "product")


# --------------------------------------------------------------------------- #
# Shared kernel helper
# --------------------------------------------------------------------------- #

def rbf_kernel_matrix(X1: np.ndarray, X2: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """RBF kernel matrix K(x_i, x_j) = exp(-gamma * ||x_i - x_j||^2)."""
    sq_dist = (
        np.sum(X1 ** 2, axis=1).reshape(-1, 1)
        + np.sum(X2 ** 2, axis=1)
        - 2 * X1 @ X2.T
    )
    return np.exp(-gamma * sq_dist)


# --------------------------------------------------------------------------- #
# rho-TMV-RKM models
# --------------------------------------------------------------------------- #

class _TMV_RKMBase:
    """Shared rho-TMV-RKM logic working on lists of per-view kernel matrices."""

    def __init__(self, eta: float = 1.0, lam: float = 1e-6, rho: float = 0.5,
                 decision: str = "beta_sum", betas: Sequence[float] | None = None):
        if decision not in DECISION_RULES:
            raise ValueError(f"decision must be one of {DECISION_RULES}, got {decision!r}")
        self.eta = eta
        self.lam = lam
        self.rho = rho
        self.decision = decision
        self.betas = betas

    # ------------------------------------------------------------------ #
    # Core solver / decision on kernels
    # ------------------------------------------------------------------ #

    def _fit_kernels(self, kernels: Sequence[np.ndarray], y: np.ndarray) -> None:
        y = np.asarray(y)
        n_views = len(kernels)
        n_samples = kernels[0].shape[0]

        self.classes_ = np.unique(y)
        self.n_views_ = n_views

        sum_K = np.sum(kernels, axis=0)
        prod_K = np.prod(kernels, axis=0)
        M = (1.0 - self.rho) * sum_K + self.rho * prod_K
        tau = (1.0 - self.rho) * n_views + self.rho

        A = np.zeros((n_samples + 1, n_samples + 1))
        A[:n_samples, :n_samples] = self.eta * M + self.lam * np.eye(n_samples)
        A[:n_samples, n_samples] = tau
        A[n_samples, :n_samples] = 1.0

        # One-vs-rest targets in {-1, +1}, one column per class.
        Y_bin = np.where(y[:, None] == self.classes_[None, :], 1.0, -1.0)
        rhs = np.vstack([tau * Y_bin, np.zeros((1, len(self.classes_)))])

        solution = np.linalg.solve(A, rhs)
        self.alphas_ = solution[:n_samples]   # (n_samples, n_classes)
        self.biases_ = solution[n_samples]    # (n_classes,)

    def _decision_kernels(self, kernels_test: Sequence[np.ndarray]) -> np.ndarray:
        """Decision scores from per-view test-vs-train kernels (n_test, n_train)."""
        if len(kernels_test) != self.n_views_:
            raise ValueError(f"Expected {self.n_views_} views, got {len(kernels_test)}")

        if self.decision == "product":
            mix = ((1.0 - self.rho) * np.sum(kernels_test, axis=0)
                   + self.rho * np.prod(kernels_test, axis=0))
        else:
            betas = (np.full(self.n_views_, 1.0 / self.n_views_)
                     if self.betas is None else np.asarray(self.betas, dtype=float))
            mix = sum(beta * K for beta, K in zip(betas, kernels_test))

        return (mix @ self.alphas_) / self.eta + self.biases_

    def _predict_from_scores(self, scores: np.ndarray) -> np.ndarray:
        self.y_pred = scores
        return self.classes_[np.argmax(scores, axis=1)]


class TMV_RKM(_TMV_RKMBase):
    """rho-TMV-RKM from raw multi-view features, RBF kernel per view."""

    def __init__(self, eta: float = 1.0, lam: float = 1e-6, rho: float = 0.5,
                 gamma_rbf: float | Sequence[float] = 1.0,
                 decision: str = "beta_sum", betas: Sequence[float] | None = None):
        super().__init__(eta=eta, lam=lam, rho=rho, decision=decision, betas=betas)
        self.gamma_rbf = gamma_rbf

    def get_params(self) -> dict:
        return {"eta": self.eta, "lam": self.lam, "rho": self.rho,
                "gamma_rbf": self.gamma_rbf, "decision": self.decision,
                "betas": self.betas}

    def _view_gammas(self, n_views: int) -> np.ndarray:
        return np.broadcast_to(np.asarray(self.gamma_rbf, dtype=float), (n_views,))

    def fit(self, X_views: Sequence[np.ndarray], y: np.ndarray) -> "TMV_RKM":
        self.X_train_ = list(X_views)
        gammas = self._view_gammas(len(X_views))
        kernels = [rbf_kernel_matrix(X, X, g) for X, g in zip(X_views, gammas)]
        self._fit_kernels(kernels, y)
        return self

    def decision_function(self, X_views: Sequence[np.ndarray]) -> np.ndarray:
        gammas = self._view_gammas(len(X_views))
        kernels_test = [rbf_kernel_matrix(X_te, X_tr, g)
                        for X_te, X_tr, g in zip(X_views, self.X_train_, gammas)]
        return self._decision_kernels(kernels_test)

    def predict(self, X_views: Sequence[np.ndarray]) -> np.ndarray:
        return self._predict_from_scores(self.decision_function(X_views))


class PrecomputedTMV_RKM(_TMV_RKMBase):
    """rho-TMV-RKM from precomputed per-view kernels.

    ``fit`` takes train-vs-train kernels (n_train, n_train);
    ``predict`` takes test-vs-train kernels (n_test, n_train).
    """

    def get_params(self) -> dict:
        return {"eta": self.eta, "lam": self.lam, "rho": self.rho,
                "decision": self.decision, "betas": self.betas}

    def fit(self, K_train: Sequence[np.ndarray], y: np.ndarray) -> "PrecomputedTMV_RKM":
        self._fit_kernels(list(K_train), y)
        return self

    def decision_function(self, K_test: Sequence[np.ndarray]) -> np.ndarray:
        return self._decision_kernels(list(K_test))

    def predict(self, K_test: Sequence[np.ndarray]) -> np.ndarray:
        return self._predict_from_scores(self.decision_function(K_test))
