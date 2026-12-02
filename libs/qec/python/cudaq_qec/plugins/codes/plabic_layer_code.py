# SPDX-FileCopyrightText: Copyright (c) 2026 Sustainable Factory Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Plabic Layer-Coded CSS Stabilizer Code plugin for NVIDIA CUDA-Q QEC.

Bridges `Signals.Plabic.RotationSystem` (`src/signals/Signals/Plabic.lean`) and
`QECLean` layer-coded CSS parity-check matrices `(H_X, H_Z)` into `cudaq_qec`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

try:
    import cudaq
    from cudaq import h, mz, qvector, x, z
except ImportError:  # pragma: no cover
    cudaq = None  # type: ignore[assignment]

try:
    import cudaq_qec as qec
except ImportError:  # pragma: no cover
    qec = None  # type: ignore[assignment]


def verify_css_orthogonality(h_x: np.ndarray, h_z: np.ndarray) -> bool:
    """Verify the symplectic CSS condition `H_X @ H_Z.T == 0 (mod 2)`."""
    hx = np.asarray(h_x, dtype=np.uint8) % 2
    hz = np.asarray(h_z, dtype=np.uint8) % 2
    if hx.ndim != 2 or hz.ndim != 2 or hx.shape[1] != hz.shape[1]:
        raise ValueError("H_X and H_Z must be 2D matrices with the same number of data qubits")
    return bool(np.all((hx @ hz.T) % 2 == 0))


def _row_to_pauli_word(row: np.ndarray, pauli: str) -> str:
    return "".join(pauli if int(bit) & 1 else "I" for bit in row)


@dataclass(frozen=True)
class PlabicLayerCodeSpec:
    """CSS parity-check specification derived from a Plabic / QECLean layer code."""

    h_x: np.ndarray
    h_z: np.ndarray
    logical_x: np.ndarray
    logical_z: np.ndarray
    name: str = "plabic_layer_code"

    def __post_init__(self) -> None:
        if not verify_css_orthogonality(self.h_x, self.h_z):
            raise ValueError("Plabic layer code violates CSS orthogonality H_X @ H_Z.T = 0 (mod 2)")

    @property
    def num_data_qubits(self) -> int:
        """Number of physical data qubits (`H_X.shape[1]`)."""
        return int(self.h_x.shape[1])

    @property
    def num_x_stabilizers(self) -> int:
        """Number of X-type stabilizer generators (`H_X.shape[0]`)."""
        return int(self.h_x.shape[0])

    @property
    def num_z_stabilizers(self) -> int:
        """Number of Z-type stabilizer generators (`H_Z.shape[0]`)."""
        return int(self.h_z.shape[0])

    def stabilizer_words(self) -> list[str]:
        """Return Pauli-string representations (`'I'/'X'/'Z'`) for all X and Z stabilizers."""
        words = [_row_to_pauli_word(r, "X") for r in self.h_x]
        words.extend(_row_to_pauli_word(r, "Z") for r in self.h_z)
        return words

    def observable_words(self) -> list[str]:
        """Return Pauli-string representations for all logical X and Z observables."""
        words = [_row_to_pauli_word(r, "X") for r in self.logical_x]
        words.extend(_row_to_pauli_word(r, "Z") for r in self.logical_z)
        return words


def steane_plabic_layer_spec() -> PlabicLayerCodeSpec:
    """Return the `[[7, 1, 3]]` self-dual Plabic/Steane CSS layer-code benchmark."""
    h = np.array(
        [
            [1, 1, 1, 1, 0, 0, 0],
            [0, 1, 1, 0, 1, 1, 0],
            [0, 0, 1, 1, 0, 1, 1],
        ],
        dtype=np.uint8,
    )
    lx = np.array([[0, 0, 0, 0, 1, 1, 1]], dtype=np.uint8)
    lz = np.array([[0, 0, 0, 0, 1, 1, 1]], dtype=np.uint8)
    return PlabicLayerCodeSpec(h_x=h, h_z=h.copy(), logical_x=lx, logical_z=lz, name="plabic_steane_7_1_3")


def surface_d3_plabic_layer_spec() -> PlabicLayerCodeSpec:
    """Return the `[[9, 1, 3]]` rotated surface-code Plabic layer-code specification."""
    h_x = np.array(
        [
            [1, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 0, 1, 1, 0, 0, 0],
            [0, 0, 0, 1, 1, 0, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1, 1],
        ],
        dtype=np.uint8,
    )
    h_z = np.array(
        [
            [1, 1, 0, 1, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 1, 0, 1, 1],
        ],
        dtype=np.uint8,
    )
    lx = np.array([[1, 1, 1, 0, 0, 0, 0, 0, 0]], dtype=np.uint8)
    lz = np.array([[1, 0, 0, 1, 0, 0, 1, 0, 0]], dtype=np.uint8)
    return PlabicLayerCodeSpec(h_x=h_x, h_z=h_z, logical_x=lx, logical_z=lz, name="plabic_surface_9_1_3")


def sample_plabic_syndrome_cudaq(
    spec: PlabicLayerCodeSpec,
    x_error_qubits: Sequence[int] = (),
    z_error_qubits: Sequence[int] = (),
    shots: int = 64,
) -> dict[str, int]:
    """Run one noiseless syndrome-extraction round in CUDA-Q with injected Pauli errors."""
    if cudaq is None:  # pragma: no cover
        raise ImportError("cudaq is required to execute syndrome extraction kernels")

    n_data = spec.num_data_qubits
    n_x = spec.num_x_stabilizers
    n_z = spec.num_z_stabilizers
    hx_flat = [int(v) for v in spec.h_x.reshape(-1)]
    hz_flat = [int(v) for v in spec.h_z.reshape(-1)]
    x_errs = [int(q) for q in x_error_qubits]
    z_errs = [int(q) for q in z_error_qubits]

    @cudaq.kernel
    def _syndrome_round(  # pragma: no cover
        n_d: int,
        n_xs: int,
        n_zs: int,
        hx: list[int],
        hz: list[int],
        x_e: list[int],
        z_e: list[int],
    ):
        data = qvector(n_d)
        anc_x = qvector(n_xs)
        anc_z = qvector(n_zs)

        for q in x_e:
            x(data[q])
        for q in z_e:
            z(data[q])

        for xi in range(n_xs):
            h(anc_x[xi])
            for di in range(n_d):
                if hx[xi * n_d + di] == 1:
                    x.ctrl(anc_x[xi], data[di])
            h(anc_x[xi])

        for zi in range(n_zs):
            for di in range(n_d):
                if hz[zi * n_d + di] == 1:
                    x.ctrl(data[di], anc_z[zi])

        mz(anc_z)
        mz(anc_x)

    counts = cudaq.sample(
        _syndrome_round,
        n_data,
        n_x,
        n_z,
        hx_flat,
        hz_flat,
        x_errs,
        z_errs,
        shots_count=shots,
    )
    return {k: int(v) for k, v in counts.items()}


class PlabicLayerCode:
    """CUDA-Q QEC `Code` plugin wrapper for Plabic / QECLean CSS layer codes."""

    def __init__(self, spec: PlabicLayerCodeSpec | None = None, **kwargs):
        self.spec = spec if spec is not None else steane_plabic_layer_spec()
        if qec is not None and hasattr(qec, "Code"):  # pragma: no cover
            qec.Code.__init__(self, **kwargs)
        if cudaq is not None:
            self.stabilizers = [
                cudaq.SpinOperator.from_word(w) for w in self.spec.stabilizer_words()
            ]
            self.pauli_observables = [
                cudaq.SpinOperator.from_word(w) for w in self.spec.observable_words()
            ]

    def get_num_data_qubits(self) -> int:
        """Return the number of data qubits required by this code."""
        return self.spec.num_data_qubits

    def get_num_ancilla_x_qubits(self) -> int:
        """Return the number of X-syndrome ancilla qubits."""
        return self.spec.num_x_stabilizers

    def get_num_ancilla_z_qubits(self) -> int:
        """Return the number of Z-syndrome ancilla qubits."""
        return self.spec.num_z_stabilizers

    def get_num_ancilla_qubits(self) -> int:
        """Return the total number of X and Z syndrome ancilla qubits."""
        return self.spec.num_x_stabilizers + self.spec.num_z_stabilizers

    def get_num_x_stabilizers(self) -> int:
        """Return the number of X-type stabilizer generators."""
        return self.spec.num_x_stabilizers

    def get_num_z_stabilizers(self) -> int:
        """Return the number of Z-type stabilizer generators."""
        return self.spec.num_z_stabilizers


if qec is not None and hasattr(qec, "code"):  # pragma: no cover
    PlabicLayerCode = qec.code("plabic_layer_code")(PlabicLayerCode)
