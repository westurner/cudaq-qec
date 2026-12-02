# SPDX-FileCopyrightText: Copyright (c) 2026 Sustainable Factory Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Complex Plabic Vector-Relation Configuration (VRC) Soft-Information Decoder for CUDA-Q QEC.

Augments binary parity-check syndrome decoding (`H e = s (mod 2)`) with:
1. Complex Plabic VRC relation-residual diagnostics `R_VRC = V @ K.T`
   (`||R_VRC||_F^2 = Tr((V K^T)(V K^T)^H)`),
2. Soft-information / homodyne log-likelihood edge weighting, and
3. McWeeny / Kovtun-Schulz cubic idempotency distillation `3 rho^2 - 2 rho^3`
   for noisy logical density matrices.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

try:
    import cudaq_qec as qec
except ImportError:  # pragma: no cover
    qec = None  # type: ignore[assignment]


def vrc_relation_residual_norm_sq(vectors: np.ndarray, relations: np.ndarray) -> float:
    """Compute Frobenius norm squared `||V @ K.T||_F^2` of the VRC orthogonality residual."""
    v = np.asarray(vectors, dtype=np.complex128)
    k = np.asarray(relations, dtype=np.complex128)
    residual = v @ k.T
    return float(np.real(np.vdot(residual, residual)))


def mcweeny_purify(rho: np.ndarray, passes: int = 1) -> np.ndarray:
    """Apply `passes` iterations of McWeeny cubic purification `rho -> 3 rho^2 - 2 rho^3`."""
    out = np.asarray(rho, dtype=np.complex128).copy()
    for _ in range(int(passes)):
        rho2 = out @ out
        out = 3.0 * rho2 - 2.0 * (rho2 @ out)
    return out


@dataclass
class PlabicVRCDecodeResult:
    """Standalone decode result compatible with `cudaq_qec.DecoderResult`."""

    converged: bool
    result: list[float]
    vrc_residual_norm_sq: float = 0.0
    matched_weight: int = 0


class PlabicVRCDecoder:
    """Soft-information syndrome + Complex Plabic VRC residual decoder."""

    def __init__(
        self,
        H: np.ndarray,
        vrc_vectors: np.ndarray | None = None,
        vrc_relations: np.ndarray | None = None,
        weights: Sequence[float] | None = None,
        **kwargs,
    ):
        if qec is not None and hasattr(qec, "Decoder"):  # pragma: no cover
            qec.Decoder.__init__(self, H)
        self.H = np.asarray(H, dtype=np.uint8) % 2
        self.n_checks, self.n_qubits = self.H.shape
        self.vrc_vectors = None if vrc_vectors is None else np.asarray(vrc_vectors, dtype=np.complex128)
        self.vrc_relations = None if vrc_relations is None else np.asarray(vrc_relations, dtype=np.complex128)
        if weights is None:
            self.weights = np.ones(self.n_qubits, dtype=np.float64)
        else:
            self.weights = np.asarray(weights, dtype=np.float64)
            if self.weights.shape != (self.n_qubits,):
                raise ValueError(f"weights must have length {self.n_qubits}")

    def vrc_residual(self) -> float:
        """Return `||V @ K.T||_F^2`, or `0.0` if no VRC matrices were supplied."""
        if self.vrc_vectors is None or self.vrc_relations is None:
            return 0.0
        return vrc_relation_residual_norm_sq(self.vrc_vectors, self.vrc_relations)

    def decode(self, syndrome: Sequence[int | float]) -> PlabicVRCDecodeResult:
        """Decode a binary syndrome using minimum-weight soft-weighted matching (weight <= 2)."""
        syn = np.asarray(syndrome, dtype=np.uint8) % 2
        if syn.shape != (self.n_checks,):
            raise ValueError(f"Expected syndrome of length {self.n_checks}, got {syn.shape}")

        vrc_res = self.vrc_residual()
        if not np.any(syn):
            return PlabicVRCDecodeResult(
                converged=True,
                result=[0.0] * self.n_qubits,
                vrc_residual_norm_sq=vrc_res,
                matched_weight=0,
            )

        best_err: np.ndarray | None = None
        best_cost = float("inf")
        best_weight = 0

        # Weight-1 exact match
        for q in range(self.n_qubits):
            if np.array_equal(self.H[:, q], syn):
                cost = float(self.weights[q])
                if cost < best_cost:
                    best_cost = cost
                    best_err = np.zeros(self.n_qubits, dtype=np.float64)
                    best_err[q] = 1.0
                    best_weight = 1

        # Weight-2 exact match if no weight-1 solution found
        if best_err is None:
            for q1 in range(self.n_qubits):
                for q2 in range(q1 + 1, self.n_qubits):
                    if np.array_equal((self.H[:, q1] ^ self.H[:, q2]), syn):
                        cost = float(self.weights[q1] + self.weights[q2])
                        if cost < best_cost:
                            best_cost = cost
                            best_err = np.zeros(self.n_qubits, dtype=np.float64)
                            best_err[q1] = 1.0
                            best_err[q2] = 1.0
                            best_weight = 2

        if best_err is not None:
            return PlabicVRCDecodeResult(
                converged=True,
                result=best_err.tolist(),
                vrc_residual_norm_sq=vrc_res,
                matched_weight=best_weight,
            )

        return PlabicVRCDecodeResult(
            converged=False,
            result=[0.0] * self.n_qubits,
            vrc_residual_norm_sq=vrc_res,
            matched_weight=0,
        )


if qec is not None and hasattr(qec, "decoder"):  # pragma: no cover
    PlabicVRCDecoder = qec.decoder("plabic_vrc_decoder")(PlabicVRCDecoder)
