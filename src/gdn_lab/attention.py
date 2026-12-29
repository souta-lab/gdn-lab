"""Causal attention baseline with the same residual MLP as GDN."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def apply_rotary(x: Tensor, base: float = 10000.0) -> Tensor:
    """Apply rotary position embeddings (RoPE) to (B, H, T, D) q/k tensors.

    Position ``t`` rotates each pair of channels ``(2i, 2i+1)`` by the angle
    ``t * base ** (-2i / D)``. ``D`` must be even. No parameters are added and
    no absolute position is ever embedded, so unseen lengths still get
    well-defined rotations.
    """
    d = x.shape[-1]
    if d % 2 != 0:
        raise ValueError(f"RoPE requires an even head dimension, got {d}")
    inv_freq = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    angles = torch.outer(torch.arange(x.shape[2], device=x.device, dtype=torch.float32), inv_freq)
    cos = angles.cos().to(x.dtype)[None, None]
    sin = angles.sin().to(x.dtype)[None, None]
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out


class CausalAttentionBlock(nn.Module):
    def __init__(self, d_model: int = 64, heads: int = 4, use_rope: bool = False) -> None:
        super().__init__()
        if d_model % heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by heads={heads}")
        self.d_model = d_model
        self.heads = heads
        self.head_dim = d_model // heads
        self.use_rope = use_rope
        self.norm = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, heads, batch_first=True)
        self.mlp_norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(),
                                 nn.Linear(4 * d_model, d_model))

    def _rope_attention(self, z: Tensor) -> Tensor:
        attn = self.attention
        b, t, _ = z.shape
        qkv = F.linear(z, attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        shape = (b, t, self.heads, self.head_dim)
        q = apply_rotary(q.reshape(shape).transpose(1, 2))
        k = apply_rotary(k.reshape(shape).transpose(1, 2))
        v = v.reshape(shape).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(b, t, self.d_model)
        return F.linear(out, attn.out_proj.weight, attn.out_proj.bias)

    def forward(self, x: Tensor) -> Tensor:
        z = self.norm(x)
        if self.use_rope:
            out = self._rope_attention(z)
        else:
            mask = torch.ones(x.shape[1], x.shape[1], device=x.device, dtype=torch.bool).triu(1)
            out, _ = self.attention(z, z, z, attn_mask=mask, need_weights=False)
        x = x + out
        return x + self.mlp(self.mlp_norm(x))
