"""Reference PyTorch implementations of Gated DeltaNet (recurrent and chunkwise/WY).

State uses the key-by-value orientation (dk, dv). The paper's value-by-key
Householder expression is its transpose.
"""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _validate_inputs(
    q: Tensor, k: Tensor, v: Tensor, alpha: Tensor, beta: Tensor,
    initial_state: Tensor | None,
) -> tuple[int, int, int, int, int, Tensor]:
    b, h, t, dk = q.shape
    dv = v.shape[-1]
    if k.shape != q.shape or v.shape[:3] != (b, h, t):
        raise ValueError("Incompatible q, k, v shapes")
    if alpha.shape != (b, h, t) or beta.shape != (b, h, t):
        raise ValueError("Gates must have shape (B,H,T)")
    state = q.new_zeros(b, h, dk, dv) if initial_state is None else initial_state
    if state.shape != (b, h, dk, dv):
        raise ValueError("initial_state must have shape (B,H,dk,dv)")
    return b, h, t, dk, dv, state


def gated_delta_recurrent(
    q: Tensor, k: Tensor, v: Tensor, alpha: Tensor, beta: Tensor,
    initial_state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Apply GDN sequentially to (B,H,T,D) inputs and (B,H,T) scalar gates.

    q and k are accepted as given, without normalization. This function
    always scales q by 1/sqrt(dk); callers must not pre-apply that scale.
    initial_state has shape (B,H,dk,dv) and is never modified in place.
    """
    b, h, t, dk, dv, state = _validate_inputs(q, k, v, alpha, beta, initial_state)
    outputs = []
    for i in range(t):
        decay = alpha[:, :, i, None, None]
        key = k[:, :, i]
        prediction = torch.einsum("bhkd,bhk->bhd", state, key)
        error = v[:, :, i] - alpha[:, :, i, None] * prediction
        state = decay * state + beta[:, :, i, None, None] * (
            key.unsqueeze(-1) * error.unsqueeze(-2)
        )
        outputs.append(torch.einsum("bhkd,bhk->bhd", state, q[:, :, i] / math.sqrt(dk)))
    out = torch.stack(outputs, dim=2) if outputs else v.new_empty(b, h, 0, dv)
    return out, state


def gated_delta_chunkwise(
    q: Tensor, k: Tensor, v: Tensor, alpha: Tensor, beta: Tensor,
    initial_state: Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[Tensor, Tensor]:
    """Apply GDN via the chunkwise parallel WY representation.

    Algebraically equivalent to ``gated_delta_recurrent`` for any positive
    ``chunk_size`` and non-negative ``alpha``. Intra-chunk WY factors are
    computed in parallel across all chunks via batched triangular solves,
    followed by an inter-chunk state recurrence of length ``ceil(T / C)``.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    b, h, t, dk, dv, state = _validate_inputs(q, k, v, alpha, beta, initial_state)
    if t == 0:
        return v.new_empty(b, h, 0, dv), state

    c = min(chunk_size, t)
    pad = (c - t % c) % c
    if pad:
        # Pad trailing steps with identity updates (alpha=1, beta=0) so the
        # final chunk state equals the exact unpadded state at step t - 1.
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        alpha = F.pad(alpha, (0, pad), value=1.0)
        beta = F.pad(beta, (0, pad), value=0.0)

    n = (t + pad) // c
    q_c = q.reshape(b, h, n, c, dk)
    k_c = k.reshape(b, h, n, c, dk)
    v_c = v.reshape(b, h, n, c, dv)
    alpha_c = alpha.reshape(b, h, n, c)
    beta_c = beta.reshape(b, h, n, c)

    # Cumulative intra-chunk decay:
    #   gamma[i]      = prod_{r=0..i} alpha[r]
    #   gamma_mat[i,j]= prod_{r=j+1..i} alpha[r]  for i >= j, else 0
    # Zero-counting avoids log(0) -> -inf - (-inf) = NaN when alpha == 0.
    is_zero = alpha_c == 0
    zero_count = is_zero.to(torch.int32).cumsum(dim=-1)
    safe_alpha = torch.where(is_zero, torch.ones_like(alpha_c), alpha_c)
    g = torch.log(safe_alpha).cumsum(dim=-1)

    tril_mask = torch.ones((c, c), dtype=torch.bool, device=q.device).tril()
    strict_tril = torch.ones((c, c), dtype=torch.bool, device=q.device).tril(diagonal=-1)
    zero_scalar = torch.zeros((), dtype=g.dtype, device=q.device)

    gamma = torch.where(zero_count > 0, zero_scalar, torch.exp(g))
    g_diff = torch.where(tril_mask, g.unsqueeze(-1) - g.unsqueeze(-2), zero_scalar)
    has_zero = (zero_count.unsqueeze(-1) - zero_count.unsqueeze(-2)) > 0
    gamma_mat = torch.where(tril_mask & ~has_zero, torch.exp(g_diff), zero_scalar)
    gamma_end = gamma_mat[..., -1, :]  # (B, H, N, C): decay from j to end of chunk

    # WY representation: solve (I + M) [W, U_tilde] = [diag(beta * gamma) K, diag(beta) V]
    # where M[i, j] = beta[i] * gamma_mat[i, j] * (k[i] . k[j]) for i > j.
    kk = torch.matmul(k_c, k_c.transpose(-1, -2))
    m_mat = (beta_c.unsqueeze(-1) * gamma_mat * kk).masked_fill(~strict_tril, 0.0)
    l_mat = torch.eye(c, dtype=q.dtype, device=q.device) + m_mat

    rhs = torch.cat(
        [(beta_c * gamma).unsqueeze(-1) * k_c, beta_c.unsqueeze(-1) * v_c],
        dim=-1,
    )
    wu = torch.linalg.solve_triangular(l_mat, rhs, upper=False, unitriangular=True)
    w, u_tilde = wu.split([dk, dv], dim=-1)

    # Intra-chunk causal attention weights A[i, j] = gamma_mat[i, j] * (q_scaled[i] . k[j]).
    q_scaled = q_c / math.sqrt(dk)
    a_mat = (gamma_mat * torch.matmul(q_scaled, k_c.transpose(-1, -2))).masked_fill(
        ~tril_mask, 0.0
    )
    q_gamma = gamma.unsqueeze(-1) * q_scaled
    k_end = gamma_end.unsqueeze(-1) * k_c
    chunk_decay = gamma[..., -1]

    # Inter-chunk recurrence over N = ceil(T / C) chunks.
    outputs = []
    for idx in range(n):
        u_chunk = u_tilde[:, :, idx] - torch.matmul(w[:, :, idx], state)
        out_chunk = (
            torch.matmul(q_gamma[:, :, idx], state)
            + torch.matmul(a_mat[:, :, idx], u_chunk)
        )
        outputs.append(out_chunk)
        state = (
            chunk_decay[:, :, idx, None, None] * state
            + torch.matmul(k_end[:, :, idx].transpose(-1, -2), u_chunk)
        )

    out = torch.cat(outputs, dim=2)
    if pad:
        out = out[:, :, :t, :]
    return out, state


class GatedDeltaNetBlock(nn.Module):
    """Pre-norm gated recurrent mixer and pre-norm residual MLP.

    ``conv_kernel_size`` > 0 enables the paper's short depthwise causal
    convolutions on the q, k and v projections (kernel width
    ``conv_kernel_size``, SiLU activation), applied before the per-head
    split and, for q/k, before L2 normalization. The default 0 disables
    them and reproduces the plain projection path exactly.

    ``chunk_size`` (when not None) routes the recurrence through
    ``gated_delta_chunkwise`` instead of ``gated_delta_recurrent``.
    """

    def __init__(
        self,
        d_model: int = 64,
        heads: int = 4,
        conv_kernel_size: int = 0,
        chunk_size: int | None = None,
    ) -> None:
        super().__init__()
        if heads <= 0 or d_model % heads:
            raise ValueError("d_model must be divisible by positive heads")
        if conv_kernel_size < 0:
            raise ValueError("conv_kernel_size must be >= 0 (0 disables the short convolutions)")
        if chunk_size is not None and chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.heads = heads
        self.head_dim = d_model // heads
        self.conv_kernel_size = conv_kernel_size
        self.chunk_size = chunk_size
        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        if conv_kernel_size > 0:
            def short_conv() -> nn.Conv1d:
                return nn.Conv1d(d_model, d_model, conv_kernel_size,
                                 groups=d_model, padding=conv_kernel_size - 1)
            self.q_conv = short_conv()
            self.k_conv = short_conv()
            self.v_conv = short_conv()
        self.alpha_proj = nn.Linear(d_model, heads)
        self.beta_proj = nn.Linear(d_model, heads)
        self.output_gate = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.mlp_norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(),
                                 nn.Linear(4 * d_model, d_model))

    def compute_gates(self, normalized_x: Tensor) -> tuple[Tensor, Tensor]:
        """Compute (B,H,T) gates from the same pre-normalized mixer input."""
        return (self.alpha_proj(normalized_x).sigmoid().transpose(1, 2),
                self.beta_proj(normalized_x).sigmoid().transpose(1, 2))

    def _apply_short_conv(self, conv: nn.Conv1d, y: Tensor) -> Tensor:
        """Causal depthwise conv over time for a (B,T,D) projection output."""
        t = y.shape[1]
        return F.silu(conv(y.transpose(1, 2))[:, :, :t].transpose(1, 2))

    def forward(self, x: Tensor) -> Tensor:
        z = self.norm(x)
        b, t, d = z.shape
        def split(y: Tensor) -> Tensor:
            return y.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        q_raw, k_raw, v_raw = self.q_proj(z), self.k_proj(z), self.v_proj(z)
        if self.conv_kernel_size > 0:
            q_raw = self._apply_short_conv(self.q_conv, q_raw)
            k_raw = self._apply_short_conv(self.k_conv, k_raw)
            v_raw = self._apply_short_conv(self.v_conv, v_raw)
        q = F.normalize(split(q_raw), dim=-1, eps=1e-6)
        k = F.normalize(split(k_raw), dim=-1, eps=1e-6)
        alpha, beta = self.compute_gates(z)
        if self.chunk_size is None:
            out, _ = gated_delta_recurrent(q, k, split(v_raw), alpha, beta)
        else:
            out, _ = gated_delta_chunkwise(
                q, k, split(v_raw), alpha, beta, chunk_size=self.chunk_size
            )
        mixed = out.transpose(1, 2).reshape(b, t, d)
        x = x + self.out_proj(mixed * self.output_gate(z).sigmoid())
        return x + self.mlp(self.mlp_norm(x))
