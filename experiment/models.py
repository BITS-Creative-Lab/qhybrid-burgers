"""Models for the adapter experiment.

Contents
--------
* ``BaseOperator``: small 1D Fourier neural operator (FNO) used as the frozen
  base operator.  Width 44, 12 Fourier modes, 3 spectral blocks (~145,465
  parameters).
* ``LoRAAdapter``: low-rank updates injected into every 1x1 convolution of the
  base (lift, the three spectral-block convolutions, projection).
* ``ClassicalFourierAdapter``: learned-frequency Fourier-feature residual.
* ``MLPAdapter``: plain two-layer MLP residual on the channel-averaged field.
* ``QuantumAdapter``: angle-encoded, layered rotation + ring-CNOT circuit with
  Pauli-Z expectations and a linear head, simulated with a pure-torch
  batched statevector simulator (no external quantum library).
* ``NoAdapter``: zero-parameter control.

All matched adapters are sized to a configurable parameter budget (default
5,000) and stay within 5% of it at the default configuration.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_WIDTH = 44
DEFAULT_MODES = 12
DEFAULT_BLOCKS = 3
DEFAULT_BUDGET = 5000
BUDGET_TOLERANCE = 0.05
MAX_QUBITS = 14
DEFAULT_QUBITS = 10
DEFAULT_LAYERS = 2
DEFAULT_BINS = 8


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def count_parameters(module: nn.Module) -> int:
    """Total number of scalar parameters, trainable or not."""
    return sum(p.numel() for p in module.parameters())


def trainable_parameter_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Base operator
# ---------------------------------------------------------------------------


class SpectralBlock(nn.Module):
    """FNO spectral block: truncated Fourier convolution + pointwise conv."""

    def __init__(self, width: int = DEFAULT_WIDTH, modes: int = DEFAULT_MODES):
        super().__init__()
        self.width = width
        self.modes = modes
        self.conv = nn.Conv1d(width, width, 1)
        scale = 1.0 / (width * math.sqrt(modes))
        self.spectral = nn.Parameter(torch.randn(width, width, modes, 2) * scale)

    def forward(self, x, conv_adapter=None, prefix: str = ""):
        y = self.conv(x)
        if conv_adapter is not None:
            y = y + conv_adapter.delta(prefix + "conv", self.conv, x, y)

        n = x.shape[-1]
        xf = torch.fft.rfft(x, dim=-1)
        m = min(self.modes, xf.shape[-1])
        weights = torch.view_as_complex(self.spectral[:, :, :m, :].contiguous())
        out = torch.einsum("bix,iox->box", xf[:, :, :m], weights)
        full = torch.zeros_like(xf)
        full[:, :, :m] = out
        spectral = torch.fft.irfft(full, n=n, dim=-1)
        return F.gelu(spectral + y)


class BaseOperator(nn.Module):
    """FNO mapping ``u0`` to ``u(T)``; shape ``[B, 1, N] -> [B, 1, N]``."""

    def __init__(
        self,
        width: int = DEFAULT_WIDTH,
        modes: int = DEFAULT_MODES,
        blocks: int = DEFAULT_BLOCKS,
    ):
        super().__init__()
        self.width = width
        self.modes = modes
        self.lift = nn.Conv1d(1, width, 1)
        self.blocks = nn.ModuleList(
            [SpectralBlock(width=width, modes=modes) for _ in range(blocks)]
        )
        self.project = nn.Conv1d(width, 1, 1)

    def features(self, x, conv_adapter=None):
        h = self.lift(x)
        if conv_adapter is not None:
            h = h + conv_adapter.delta("lift", self.lift, x, h)
        for i, block in enumerate(self.blocks):
            h = block(h, conv_adapter=conv_adapter, prefix=f"block{i}.")
        return h

    def forward(self, x, conv_adapter=None, feature_adapter=None):
        h = self.features(x, conv_adapter=conv_adapter)
        if feature_adapter is not None:
            h = h + feature_adapter(h)
        y = self.project(h)
        if conv_adapter is not None:
            y = y + conv_adapter.delta("project", self.project, h, y)
        return y


def forward_with_adapter(base: BaseOperator, adapter, x):
    """Run the base with the adapter in the placement it declares."""
    if adapter is None or getattr(adapter, "placement", "none") == "none":
        return base(x)
    if adapter.placement == "conv":
        return base(x, conv_adapter=adapter)
    return base(x, feature_adapter=adapter)


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------


class _LoRAPair(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, rank: int):
        super().__init__()
        self.A = nn.Parameter(torch.randn(rank, in_channels) / math.sqrt(in_channels))
        self.B = nn.Parameter(torch.zeros(out_channels, rank))

    def delta(self, x):
        weight = torch.mm(self.B, self.A).unsqueeze(-1)
        return F.conv1d(x, weight)


def _iter_base_convs(base: BaseOperator):
    yield "lift", base.lift
    for i, block in enumerate(base.blocks):
        yield f"block{i}.conv", block.conv
    yield "project", base.project


class LoRAAdapter(nn.Module):
    """Rank-``r`` updates on every 1x1 convolution of the base.

    Parameter count is ``2 * (width + 1 + width * blocks) * r``
    (45+88+88+88+45 = 354 per rank for the default base); rank 14 gives
    4,956 parameters.
    """

    placement = "conv"

    def __init__(self, base: BaseOperator, rank: int = 14, scale: float = 1.0):
        super().__init__()
        self.rank = rank
        self.scale = scale
        pairs = {}
        for name, conv in _iter_base_convs(base):
            out_c, in_c, _ = conv.weight.shape
            pairs[name.replace(".", "_")] = _LoRAPair(in_c, out_c, rank)
        self.pairs = nn.ModuleDict(pairs)

    def delta(self, name, module, x, y):
        key = name.replace(".", "_")
        return self.scale * self.pairs[key].delta(x)

    def forward(self, h):  # pragma: no cover - conv adapters are not called this way
        raise RuntimeError("LoRAAdapter is a conv adapter; use BaseOperator(conv_adapter=...)")


# ---------------------------------------------------------------------------
# Classical feature adapters
# ---------------------------------------------------------------------------


class ClassicalFourierAdapter(nn.Module):
    """Learned-frequency Fourier residual, shared across channels.

    ``n_freqs`` learned frequencies, and a linear map from the channel-pooled
    field to ``2 * n_freqs`` sin/cos amplitudes.  Parameter count is
    ``(2 * width + 3) * n_freqs``; 55 frequencies gives 5,005 parameters for
    the default width of 44.
    """

    placement = "feature"

    def __init__(self, width: int = DEFAULT_WIDTH, n_freqs: int = 55):
        super().__init__()
        self.width = width
        self.n_freqs = n_freqs
        self.freqs = nn.Parameter(torch.linspace(0.5, 0.5 * n_freqs, n_freqs))
        self.head = nn.Linear(width, 2 * n_freqs)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, h):
        b, w, n = h.shape
        pooled = h.mean(dim=-1)  # [B, W]
        amps = self.head(pooled)  # [B, 2K]
        x = torch.linspace(0.0, 2.0 * math.pi, n, device=h.device, dtype=h.dtype)
        phase = self.freqs[:, None] * x[None, :]  # [K, N]
        basis = torch.cat([torch.sin(phase), torch.cos(phase)], dim=0)  # [2K, N]
        res = amps @ basis / math.sqrt(2.0 * self.n_freqs)
        return res[:, None, :].expand(b, w, n)


class MLPAdapter(nn.Module):
    """Two-layer MLP on the channel-averaged field, broadcast over channels.

    ``bins -> hidden -> bins`` with ``bins = 128``: parameter count is
    ``257 * hidden + 128``; hidden 19 gives 5,011 parameters.
    """

    placement = "feature"

    def __init__(self, width: int = DEFAULT_WIDTH, hidden: int = 19, bins: int = 128):
        super().__init__()
        self.width = width
        self.hidden = hidden
        self.bins = bins
        self.fc1 = nn.Linear(bins, hidden)
        self.fc2 = nn.Linear(hidden, bins)
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h):
        b, w, n = h.shape
        pooled = h.mean(dim=1, keepdim=True)  # [B, 1, N]
        x = F.adaptive_avg_pool1d(pooled, self.bins).flatten(1)  # [B, bins]
        y = F.gelu(self.fc1(x))
        y = self.fc2(y)[:, None, :]  # [B, 1, bins]
        if n != self.bins:
            y = F.interpolate(y, size=n, mode="linear", align_corners=False)
        return y.expand(b, w, n)


class NoAdapter(nn.Module):
    """Zero-parameter control: the frozen base with no residual."""

    placement = "none"

    def forward(self, h):
        return torch.zeros_like(h)


# ---------------------------------------------------------------------------
# Statevector simulator
# ---------------------------------------------------------------------------


def _to_complex(real: torch.Tensor) -> torch.Tensor:
    return torch.complex(real, torch.zeros_like(real))


def rx_matrix(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta / 2.0)
    s = torch.sin(theta / 2.0)
    row0 = torch.stack([_to_complex(c), torch.complex(torch.zeros_like(s), -s)], dim=-1)
    row1 = torch.stack([torch.complex(torch.zeros_like(s), -s), _to_complex(c)], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def ry_matrix(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta / 2.0)
    s = torch.sin(theta / 2.0)
    row0 = torch.stack([c, -s], dim=-1)
    row1 = torch.stack([s, c], dim=-1)
    real = torch.stack([row0, row1], dim=-2)
    return _to_complex(real)


def rz_matrix(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta / 2.0)
    s = torch.sin(theta / 2.0)
    d0 = torch.complex(c, -s)
    d1 = torch.complex(c, s)
    zero = torch.zeros_like(d0)
    row0 = torch.stack([d0, zero], dim=-1)
    row1 = torch.stack([zero, d1], dim=-1)
    return torch.stack([row0, row1], dim=-2)


H_MATRIX = torch.tensor(
    [[1.0, 1.0], [1.0, -1.0]], dtype=torch.complex64
) / math.sqrt(2.0)


class StatevectorSimulator:
    """Batched pure-torch statevector simulator (big-endian qubit order)."""

    def __init__(
        self,
        n_qubits: int,
        entangle: bool = True,
        max_qubits: int = MAX_QUBITS,
        safety_fraction: float = 0.25,
        peak_factor: float = 4.0,
    ):
        if not 2 <= n_qubits <= max_qubits:
            raise ValueError(f"n_qubits must be in [2, {max_qubits}], got {n_qubits}")
        if not 0.0 < safety_fraction <= 1.0:
            raise ValueError("safety_fraction must be in (0, 1]")
        self.n = int(n_qubits)
        self.entangle = bool(entangle)
        self.safety_fraction = float(safety_fraction)
        self.peak_factor = float(peak_factor)
        self.dtype = torch.complex64
        self._cache: dict = {}

    # -- memory guard -------------------------------------------------------

    def _check_memory(self, batch: int, device: torch.device, itemsize: int = 8):
        state_bytes = batch * (1 << self.n) * itemsize
        needed = state_bytes * self.peak_factor
        if device.type == "cuda":
            free, _total = torch.cuda.mem_get_info(device)
            budget = free * self.safety_fraction
            where = f"free VRAM {free / 2**20:.0f} MiB"
        else:
            try:
                import psutil

                budget = psutil.virtual_memory().available * self.safety_fraction
                where = f"available RAM {budget / 2**20:.0f} MiB budget"
            except Exception:  # pragma: no cover - psutil is a project dependency
                return
        if needed > budget:
            raise MemoryError(
                f"statevector for batch={batch}, n_qubits={self.n} needs "
                f"~{needed / 2**20:.1f} MiB (peak), over the "
                f"{self.safety_fraction:.0%} safety budget ({where})"
            )

    # -- state preparation and gates ---------------------------------------

    def zero_state(self, batch: int, device=None, dtype=None):
        dtype = self.dtype if dtype is None else dtype
        state = torch.zeros(batch, 1 << self.n, device=device, dtype=dtype)
        state[:, 0] = 1.0
        return state

    def apply_gate(self, state, matrix, qubit: int):
        b = state.shape[0]
        left = 1 << qubit
        right = 1 << (self.n - qubit - 1)
        s = state.view(b, left, 2, right)
        matrix = matrix.to(device=state.device, dtype=state.dtype)
        if matrix.dim() == 2:
            out = torch.einsum("ai,bmij->bmaj", matrix, s)
        else:
            out = torch.einsum("bai,bmij->bmaj", matrix, s)
        return out.reshape(b, 1 << self.n)

    def _perm(self, control: int, target: int, device):
        key = ("perm", control, target, str(device))
        if key not in self._cache:
            idx = torch.arange(1 << self.n, device=device)
            bit = (idx >> (self.n - 1 - control)) & 1
            self._cache[key] = idx ^ (bit << (self.n - 1 - target))
        return self._cache[key]

    def cnot(self, state, control: int, target: int):
        if control == target:
            return state
        return state.index_select(1, self._perm(control, target, state.device))

    def encode_ry(self, state, angles):
        for q in range(self.n):
            state = self.apply_gate(state, ry_matrix(angles[:, q]), q)
        return state

    def run(self, angles, rotations=None):
        """Encode ``angles`` with RY, apply ``rotations`` layers, return state.

        ``angles``: ``[B, n]`` real.  ``rotations``: ``[L, 3, n]`` real, with
        channel order ``(rx, ry, rz)``.  Each layer applies RZ, then RX, then
        RY (combined into one 2x2 gate), followed by a ring of CNOTs when
        ``entangle`` is true.  The final RY/CNOT placement keeps gradients to
        every rotation parameter non-zero.
        """
        b = angles.shape[0]
        itemsize = 16 if angles.dtype == torch.float64 else 8
        self._check_memory(b, angles.device, itemsize=itemsize)
        dtype = torch.complex128 if angles.dtype == torch.float64 else torch.complex64
        state = self.zero_state(b, device=angles.device, dtype=dtype)
        state = self.encode_ry(state, angles)
        if rotations is not None:
            if rotations.shape[-1] != self.n:
                raise ValueError(
                    f"rotations last dim {rotations.shape[-1]} != n_qubits {self.n}"
                )
            for layer in range(rotations.shape[0]):
                for q in range(self.n):
                    u = torch.matmul(
                        torch.matmul(
                            ry_matrix(rotations[layer, 1, q]),
                            rx_matrix(rotations[layer, 0, q]),
                        ),
                        rz_matrix(rotations[layer, 2, q]),
                    )
                    state = self.apply_gate(state, u, q)
                if self.entangle and self.n > 1:
                    for q in range(self.n):
                        state = self.cnot(state, q, (q + 1) % self.n)
        return state

    # -- measurement --------------------------------------------------------

    def _signs(self, device, dtype):
        key = ("signs", str(device), str(dtype))
        if key not in self._cache:
            idx = torch.arange(1 << self.n, device=device)
            shifts = torch.arange(self.n - 1, -1, -1, device=device)[:, None]
            bits = ((idx[None, :] >> shifts) & 1).to(dtype)
            self._cache[key] = 1.0 - 2.0 * bits
        return self._cache[key]

    def z_expectations(self, state):
        probs = state.real ** 2 + state.imag ** 2
        signs = self._signs(state.device, probs.dtype)
        return probs @ signs.t()

    def correlation(self, state, q1: int, q2: int):
        probs = state.real ** 2 + state.imag ** 2
        signs = self._signs(state.device, probs.dtype)
        return (probs * signs[q1] * signs[q2]).sum(dim=-1)

    def reduced_purity(self, state, qubit: int):
        b = state.shape[0]
        left = 1 << qubit
        right = 1 << (self.n - qubit - 1)
        psi = state.view(b, left, 2, right).permute(0, 2, 1, 3).reshape(b, 2, -1)
        rho = torch.einsum("bae,bce->bac", psi, psi.conj())
        return torch.einsum("bac,bca->b", rho, rho).real


# ---------------------------------------------------------------------------
# Quantum adapter
# ---------------------------------------------------------------------------


def _quantum_dims(budget: float, width: int, n_qubits: int, bins: int, layers: int):
    """Pick ``(bins_out, extra)`` so the quantum adapter hits the budget.

    Parameter count is ``bins*n + n + 3*layers*n`` (encoding and rotations)
    plus ``(n+1) * (width*bins_out + extra)`` for the head.  ``extra`` head
    outputs form a small channel-shared residual, which lets the count land
    within a few parameters of the budget.
    """
    fixed = bins * n_qubits + n_qubits + 3 * layers * n_qubits
    per_bin = (n_qubits + 1) * width
    best = None
    for bins_out in range(1, 32):
        base_count = fixed + per_bin * bins_out
        if base_count > budget * 1.25 and bins_out > 1:
            break
        for extra in range(0, width + 1):
            total = base_count + (n_qubits + 1) * extra
            if best is None or abs(total - budget) < abs(best[0] - budget):
                best = (total, bins_out, extra)
    return best


class QuantumAdapter(nn.Module):
    """Angle-encoded variational circuit residual adapter.

    Default: 10 qubits, 8 pooled input bins, 2 layers of RX/RY/RZ rotations
    and a ring of CNOTs, Pauli-Z expectations, linear head to a
    ``[B, width, bins_out]`` residual.  ``entangle=False`` removes every CNOT
    while keeping the parameter count identical (the ablated control).
    """

    placement = "feature"

    def __init__(
        self,
        width: int = DEFAULT_WIDTH,
        n_qubits: int = DEFAULT_QUBITS,
        bins: int = DEFAULT_BINS,
        bins_out: int | None = None,
        extra: int = 0,
        layers: int = DEFAULT_LAYERS,
        entangle: bool = True,
        budget: float | None = DEFAULT_BUDGET,
        safety_fraction: float = 0.25,
    ):
        super().__init__()
        if budget is not None:
            _, bins_out, extra = _quantum_dims(budget, width, n_qubits, bins, layers)
        if bins_out is None:
            bins_out = 10
        if bins_out < 1:
            raise ValueError("bins_out must be >= 1")
        self.width = width
        self.n_qubits = n_qubits
        self.bins = bins
        self.bins_out = bins_out
        self.extra = extra
        self.layers = layers
        self.entangle = entangle

        self.encode = nn.Linear(bins, n_qubits)
        self.rotations = nn.Parameter(torch.empty(layers, 3, n_qubits))
        nn.init.uniform_(self.rotations, -0.1, 0.1)
        self.head = nn.Linear(n_qubits, width * bins_out + extra)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        self.sim = StatevectorSimulator(
            n_qubits, entangle=entangle, safety_fraction=safety_fraction
        )

    def forward(self, h):
        b, w, n = h.shape
        pooled = F.adaptive_avg_pool1d(h, self.bins).mean(dim=1)  # [B, bins]
        angles = self.encode(pooled)  # [B, n_qubits]
        state = self.sim.run(angles, self.rotations)
        z = self.sim.z_expectations(state)  # [B, n_qubits]
        out = self.head(z)  # [B, width*bins_out + extra]

        main = out[:, : w * self.bins_out].view(b, w, self.bins_out)
        res = main
        if n != self.bins_out:
            res = F.interpolate(main, size=n, mode="linear", align_corners=False)
        if self.extra > 0:
            tail = out[:, w * self.bins_out:]
            tail = F.interpolate(
                tail[:, None, :], size=n, mode="linear", align_corners=False
            )
            res = res + tail
        return res


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

MATCHED_ADAPTERS = ("quantum", "quantum_ablated", "lora", "fourier", "mlp")
ALL_ADAPTERS = MATCHED_ADAPTERS + ("no_adapter",)
# Feature-map (pointwise) adapters: act on the base's last hidden feature map
# (batch, channels, grid) and return a residual of the same shape, keeping full
# spatial resolution (no pooling over the grid).  Kept in a separate tuple so the
# original in-layer / pooled adapters are unchanged and remain the reference.
FM_ADAPTERS = ("mlp_fm", "fourier_fm", "quantum_fm", "quantum_ablated_fm", "lora_fm")


def build_adapter(
    name: str,
    base: BaseOperator,
    budget: float = DEFAULT_BUDGET,
    n_qubits: int = DEFAULT_QUBITS,
    layers: int = DEFAULT_LAYERS,
    safety_fraction: float = 0.25,
) -> nn.Module:
    """Build one adapter sized to ``budget`` (except controls)."""
    if name == "quantum":
        return QuantumAdapter(
            width=base.width,
            n_qubits=n_qubits,
            layers=layers,
            entangle=True,
            budget=budget,
            safety_fraction=safety_fraction,
        )
    if name == "quantum_ablated":
        return QuantumAdapter(
            width=base.width,
            n_qubits=n_qubits,
            layers=layers,
            entangle=False,
            budget=budget,
            safety_fraction=safety_fraction,
        )
    if name == "lora":
        per_rank = 2 * (base.width + 1) + 2 * base.width * len(base.blocks)
        rank = max(1, int(round(budget / float(per_rank))))
        return LoRAAdapter(base, rank=rank)
    if name == "fourier":
        per_freq = 2 * base.width + 3
        n_freqs = max(1, int(round(budget / float(per_freq))))
        return ClassicalFourierAdapter(width=base.width, n_freqs=n_freqs)
    if name == "mlp":
        hidden = max(1, int(round((budget - 128.0) / 257.0)))
        return MLPAdapter(width=base.width, hidden=hidden)
    if name == "no_adapter":
        return NoAdapter()
    if name in FM_ADAPTERS:
        return build_feature_map_adapter(
            name,
            base,
            budget=budget,
            n_qubits=n_qubits,
            layers=layers,
            safety_fraction=safety_fraction,
        )
    raise ValueError(
        f"unknown adapter {name!r}; expected one of {sorted(ALL_ADAPTERS)}"
    )


# ---------------------------------------------------------------------------
# Feature-map (pointwise) adapters
# ---------------------------------------------------------------------------
#
# Every adapter below acts *pointwise* on the base's last hidden feature map
# ``h`` of shape ``(batch, channels, grid)`` and returns a residual of the same
# shape.  No pooling over the grid is performed, so full spatial resolution is
# preserved.  The residual is added to ``h`` in ``BaseOperator.forward`` (the
# ``feature_adapter`` slot), before the final projection.  The last linear layer
# of each adapter is zero-initialised so the adapter emits exactly zero residual
# at initialisation while still receiving non-zero gradients.


def _reshape_feature_map(h):
    """``(B, W, N) -> (B*N, W)`` for pointwise (per-grid-point) processing."""
    b, w, n = h.shape
    return h.permute(0, 2, 1).reshape(b * n, w), b, n, w


def _restore_feature_map(y, b, n, w):
    """``(B*N, W) -> (B, W, N)``."""
    return y.reshape(b, n, w).permute(0, 2, 1)


class MLPFeatureMapAdapter(nn.Module):
    """Pointwise MLP: ``channels -> hidden -> channels`` at every grid point.

    Parameter count is ``2 * width * hidden + hidden + width``.
    """

    placement = "feature"

    def __init__(self, width: int = DEFAULT_WIDTH, hidden: int = 19):
        super().__init__()
        self.width = width
        self.hidden = hidden
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)  # zero-init last linear
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h):
        x, b, n, w = _reshape_feature_map(h)
        y = F.gelu(self.fc1(x))
        y = self.fc2(y)
        return _restore_feature_map(y, b, n, w)


class FourierFeatureMapAdapter(nn.Module):
    """Pointwise Fourier feature adapter.

    ``channels -> k features``, modulate by sin/cos of learned frequencies at
    each grid point, ``k features -> channels``.  The frequency is applied per
    grid point from its coordinate, so the transform is pointwise over the grid.

    Parameter count is ``2 * width * k + 2 * k + width``.
    """

    placement = "feature"

    def __init__(self, width: int = DEFAULT_WIDTH, k: int = 55):
        super().__init__()
        self.width = width
        self.k = k
        self.freqs = nn.Parameter(torch.linspace(0.5, 0.5 * k, k))
        self.enc = nn.Linear(width, k)
        self.dec = nn.Linear(k, width)
        nn.init.normal_(self.enc.weight, std=0.02)
        nn.init.zeros_(self.enc.bias)
        nn.init.zeros_(self.dec.weight)  # zero-init last linear
        nn.init.zeros_(self.dec.bias)

    def forward(self, h):
        x, b, n, w = _reshape_feature_map(h)
        feats = self.enc(x).reshape(b, n, self.k)  # [B, N, k]
        xg = torch.linspace(
            0.0, 2.0 * math.pi, n, device=h.device, dtype=h.dtype
        )  # [N]
        phase = self.freqs[None, :] * xg[:, None]  # [N, k]
        mix = torch.sin(phase) + torch.cos(phase)  # [N, k]
        modulated = feats * mix[None, :, :]        # [B, N, k]
        y = self.dec(modulated.reshape(b * n, self.k))
        return _restore_feature_map(y, b, n, w)


class _QuantumFeatureMapBase(nn.Module):
    """Shared body for the quantum feature-map adapters.

    Each grid point is encoded to ``n_qubits`` angles, passed through the
    statevector simulator (batched over all grid points), measured with Pauli-Z,
    and mapped back to ``width`` channels by a zero-initialised head.
    """

    placement = "feature"

    def __init__(
        self,
        width: int = DEFAULT_WIDTH,
        n_qubits: int = DEFAULT_QUBITS,
        layers: int = DEFAULT_LAYERS,
        entangle: bool = True,
        budget: float | None = DEFAULT_BUDGET,
        safety_fraction: float = 0.25,
    ):
        super().__init__()
        self.width = width
        self.n_qubits = n_qubits
        self.layers = layers
        self.entangle = entangle
        if budget is not None:
            _, n_qubits, layers = _quantum_fm_dims(budget, width)
            self.n_qubits = n_qubits
            self.layers = layers
        self.encode = nn.Linear(width, n_qubits)
        self.rotations = nn.Parameter(torch.empty(layers, 3, n_qubits))
        nn.init.uniform_(self.rotations, -0.1, 0.1)
        self.head = nn.Linear(n_qubits, width)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.weight)   # zero-init last linear
        nn.init.zeros_(self.head.bias)
        self.sim = StatevectorSimulator(
            n_qubits, entangle=entangle, safety_fraction=safety_fraction
        )

    def forward(self, h):
        x, b, n, w = _reshape_feature_map(h)          # [B*N, W]
        angles = self.encode(x)                       # [B*N, n_qubits]
        state = self.sim.run(angles, self.rotations)  # [B*N, 2**n_qubits]
        z = self.sim.z_expectations(state)            # [B*N, n_qubits]
        y = self.head(z)                              # [B*N, width], zero at init
        return _restore_feature_map(y, b, n, w)


class QuantumFeatureMapAdapter(_QuantumFeatureMapBase):
    """Entangled quantum feature-map adapter (ring CNOTs present)."""

    def __init__(self, **kwargs):
        super().__init__(entangle=True, **kwargs)


class QuantumFeatureMapAblatedAdapter(_QuantumFeatureMapBase):
    """Entanglement-ablated quantum feature-map adapter (product state)."""

    def __init__(self, **kwargs):
        super().__init__(entangle=False, **kwargs)


class LoRAFeatureMapAdapter(nn.Module):
    """Pointwise low-rank bottleneck ``channels -> rank -> channels``.

    Equivalent to a rank-``rank`` 1x1 convolution applied independently at every
    grid point.  ``B`` is zero-initialised, so the residual is exactly zero at
    init while still receiving a non-zero gradient through ``A``.

    Parameter count is ``2 * width * rank``.
    """

    placement = "feature"

    def __init__(self, width: int = DEFAULT_WIDTH, rank: int = 14):
        super().__init__()
        self.width = width
        self.rank = rank
        self.A = nn.Parameter(torch.randn(rank, width) / math.sqrt(width))
        self.B = nn.Parameter(torch.zeros(width, rank))  # zero-init last linear

    def forward(self, h):
        x, b, n, w = _reshape_feature_map(h)            # [B*N, W]
        delta = x @ self.A.T @ self.B.T                 # [B*N, W]
        return _restore_feature_map(delta, b, n, w)


def _quantum_fm_dims(budget: float, width: int):
    """Pick ``(n_qubits, layers)`` for the quantum feature-map adapter.

    Parameter count is ``n_qubits * (2 * width + 1 + 3 * layers) + width``
    (encode + head + rotations).  ``n_qubits`` is kept as small as possible for
    speed (the simulator is batched over all grid points), then ``layers`` is
    raised to hit the budget.
    """
    best = None
    # n_qubits is capped at 6 for speed: the simulator is batched over every
    # grid point (batch * grid points), so large statevectors are prohibitive.
    # layers is then raised to hit the budget.
    for nq in range(2, min(6, MAX_QUBITS) + 1):
        for L in range(1, 201):
            total = nq * (2 * width + 1 + 3 * L) + width
            if best is None or abs(total - budget) < abs(best[0] - budget):
                best = (total, nq, L)
    return best


def build_feature_map_adapter(
    name: str,
    base: BaseOperator,
    budget: float = DEFAULT_BUDGET,
    n_qubits: int = DEFAULT_QUBITS,
    layers: int = DEFAULT_LAYERS,
    safety_fraction: float = 0.25,
) -> nn.Module:
    """Build one feature-map adapter sized to ``budget``."""
    width = base.width
    if name == "mlp_fm":
        hidden = max(1, int(round((budget - width) / float(2 * width + 1))))
        return MLPFeatureMapAdapter(width=width, hidden=hidden)
    if name == "fourier_fm":
        k = max(1, int(round((budget - width) / float(2 * width + 2))))
        return FourierFeatureMapAdapter(width=width, k=k)
    if name == "lora_fm":
        rank = max(1, int(round(budget / float(2 * width))))
        return LoRAFeatureMapAdapter(width=width, rank=rank)
    if name == "quantum_fm":
        return QuantumFeatureMapAdapter(
            width=width,
            n_qubits=n_qubits,
            layers=layers,
            budget=budget,
            safety_fraction=safety_fraction,
        )
    if name == "quantum_ablated_fm":
        return QuantumFeatureMapAblatedAdapter(
            width=width,
            n_qubits=n_qubits,
            layers=layers,
            budget=budget,
            safety_fraction=safety_fraction,
        )
    raise ValueError(f"unknown feature-map adapter {name!r}")
