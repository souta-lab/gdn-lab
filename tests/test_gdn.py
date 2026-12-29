import math

import pytest
import torch

import gdn_lab.gdn as gdn
from gdn_lab.attention import CausalAttentionBlock
from gdn_lab.recall import RecallConfig, make_batch


def inputs():
    gen = torch.Generator().manual_seed(7)
    shapes = [(2, 3, 5, 4), (2, 3, 5, 4), (2, 3, 5, 6),
              (2, 3, 5), (2, 3, 5), (2, 3, 4, 6)]
    return [torch.randn(s, generator=gen, dtype=torch.float64) for s in shapes]


def test_frozen_state():
    q, k, v, a, b, s = inputs()
    original = s.clone()
    out, state = gdn.gated_delta_recurrent(q, k, v, torch.ones_like(a), torch.zeros_like(b), s)
    assert torch.equal(state, s)
    assert torch.equal(s, original)
    expected = torch.einsum("bhkd,bhtk->bhtd", s, q / math.sqrt(q.shape[-1]))
    torch.testing.assert_close(out, expected, atol=1e-14, rtol=1e-14)


def test_decay():
    q, k, v, a, b, s = inputs()
    _, state = gdn.gated_delta_recurrent(q, k, v, torch.full_like(a, 0.5), torch.zeros_like(b), s)
    assert torch.equal(state, 0.5 ** q.shape[2] * s)
    torch.testing.assert_close(state.norm(), s.norm() * 0.5 ** q.shape[2])


def test_shapes():
    q, k, v, a, b, _ = inputs()
    out, state = gdn.gated_delta_recurrent(q, k, v, a.sigmoid(), b.sigmoid())
    assert out.shape == (2, 3, 5, 6)
    assert state.shape == (2, 3, 4, 6)


def test_householder_equivalence():
    q, k, v, a, b, initial = inputs()
    a, b = a.sigmoid(), b.sigmoid()
    actual, final = gdn.gated_delta_recurrent(q, k, v, a, b, initial)
    # Independent literal loop: paper orientation is (dv, dk).
    expected = torch.empty_like(actual)
    reference = torch.empty_like(final)
    for batch in range(q.shape[0]):
        for head in range(q.shape[1]):
            state = initial[batch, head].T.clone()
            for t in range(q.shape[2]):
                key, value = k[batch, head, t], v[batch, head, t]
                state = (a[batch, head, t] * state @
                         (torch.eye(key.numel(), dtype=q.dtype) -
                          b[batch, head, t] * torch.outer(key, key)) +
                         b[batch, head, t] * torch.outer(value, key))
                expected[batch, head, t] = state @ q[batch, head, t] / math.sqrt(key.numel())
            reference[batch, head] = state.T
    assert (actual - expected).abs().max() < 1e-10
    assert (final - reference).abs().max() < 1e-10


def test_chunkwise():
    q, k, v, a, b, s = inputs()
    original = s.clone()
    expected = gdn.gated_delta_recurrent(q, k, v, a.sigmoid(), b.sigmoid(), s)
    actual = gdn.gated_delta_chunkwise(q, k, v, a.sigmoid(), b.sigmoid(), s)
    assert torch.equal(s, original)
    for x, y in zip(actual, expected):
        torch.testing.assert_close(x, y, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize(
    ("seq_len", "chunk_size"),
    [(1, 1), (1, 4), (5, 64), (7, 3), (16, 4), (35, 16)],
)
@pytest.mark.parametrize("with_initial_state", [False, True])
def test_chunkwise_matches_recurrent_shapes_and_chunks(seq_len, chunk_size, with_initial_state):
    gen = torch.Generator().manual_seed(100 + seq_len * 7 + chunk_size)
    b, h, dk, dv = 2, 3, 8, 6
    q = torch.nn.functional.normalize(torch.randn(b, h, seq_len, dk, generator=gen, dtype=torch.float64), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(b, h, seq_len, dk, generator=gen, dtype=torch.float64), dim=-1)
    v = torch.randn(b, h, seq_len, dv, generator=gen, dtype=torch.float64)
    a = torch.randn(b, h, seq_len, generator=gen, dtype=torch.float64).sigmoid()
    beta = torch.randn(b, h, seq_len, generator=gen, dtype=torch.float64).sigmoid()
    s0 = torch.randn(b, h, dk, dv, generator=gen, dtype=torch.float64) if with_initial_state else None
    expected = gdn.gated_delta_recurrent(q, k, v, a, beta, s0)
    actual = gdn.gated_delta_chunkwise(q, k, v, a, beta, s0, chunk_size=chunk_size)
    for x, y in zip(actual, expected):
        torch.testing.assert_close(x, y, atol=1e-10, rtol=1e-10)


def test_chunkwise_float32_equivalence():
    gen = torch.Generator().manual_seed(42)
    b, h, t, dk, dv = 2, 4, 67, 16, 16
    q = torch.nn.functional.normalize(torch.randn(b, h, t, dk, generator=gen), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(b, h, t, dk, generator=gen), dim=-1)
    v = torch.randn(b, h, t, dv, generator=gen)
    a = torch.randn(b, h, t, generator=gen).sigmoid()
    beta = torch.randn(b, h, t, generator=gen).sigmoid()
    s0 = torch.randn(b, h, dk, dv, generator=gen)
    expected = gdn.gated_delta_recurrent(q, k, v, a, beta, s0)
    actual = gdn.gated_delta_chunkwise(q, k, v, a, beta, s0, chunk_size=16)
    for x, y in zip(actual, expected):
        torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)


def test_chunkwise_edge_cases():
    # Empty sequence
    q = torch.empty(2, 3, 0, 4)
    v = torch.empty(2, 3, 0, 6)
    out, state = gdn.gated_delta_chunkwise(q, q, v, torch.empty(2, 3, 0), torch.empty(2, 3, 0), chunk_size=4)
    assert out.shape == (2, 3, 0, 6)
    assert torch.equal(state, torch.zeros(2, 3, 4, 6))

    # Exact zero decay (hard reset) in mixed positions must not produce NaNs
    q, k, v, a, b, s = inputs()
    a_zero = a.sigmoid()
    a_zero[:, :, 2] = 0.0
    a_zero[0, 1, 0] = 0.0
    b_sig = b.sigmoid()
    expected = gdn.gated_delta_recurrent(q, k, v, a_zero, b_sig, s)
    actual = gdn.gated_delta_chunkwise(q, k, v, a_zero, b_sig, s, chunk_size=3)
    for x, y in zip(actual, expected):
        assert torch.isfinite(x).all()
        torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)

    # Invalid chunk_size
    with pytest.raises(ValueError):
        gdn.gated_delta_chunkwise(q, k, v, a.sigmoid(), b_sig, s, chunk_size=0)


def test_chunkwise_gradients_match_recurrent():
    gen = torch.Generator().manual_seed(99)
    b, h, t, dk, dv = 2, 3, 19, 6, 5
    base = [
        torch.nn.functional.normalize(torch.randn(b, h, t, dk, generator=gen, dtype=torch.float64), dim=-1),
        torch.nn.functional.normalize(torch.randn(b, h, t, dk, generator=gen, dtype=torch.float64), dim=-1),
        torch.randn(b, h, t, dv, generator=gen, dtype=torch.float64),
        torch.randn(b, h, t, generator=gen, dtype=torch.float64).sigmoid(),
        torch.randn(b, h, t, generator=gen, dtype=torch.float64).sigmoid(),
        torch.randn(b, h, dk, dv, generator=gen, dtype=torch.float64),
    ]
    rec_args = [x.clone().requires_grad_(True) for x in base]
    chk_args = [x.clone().requires_grad_(True) for x in base]

    out_r, st_r = gdn.gated_delta_recurrent(*rec_args)
    (out_r.square().mean() + 0.5 * st_r.square().mean()).backward()

    out_c, st_c = gdn.gated_delta_chunkwise(*chk_args, chunk_size=6)
    (out_c.square().mean() + 0.5 * st_c.square().mean()).backward()

    torch.testing.assert_close(out_c, out_r, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(st_c, st_r, atol=1e-10, rtol=1e-10)
    for r_arg, c_arg in zip(rec_args, chk_args):
        torch.testing.assert_close(c_arg.grad, r_arg.grad, atol=1e-10, rtol=1e-10)


def test_block_chunkwise_matches_recurrent():
    torch.manual_seed(11)
    rec_block = gdn.GatedDeltaNetBlock(16, 4).double()
    chk_block = gdn.GatedDeltaNetBlock(16, 4, chunk_size=4).double()
    chk_block.load_state_dict(rec_block.state_dict())

    x_rec = torch.randn(2, 13, 16, dtype=torch.float64, requires_grad=True)
    x_chk = x_rec.detach().clone().requires_grad_(True)

    y_rec = rec_block(x_rec)
    y_chk = chk_block(x_chk)
    torch.testing.assert_close(y_chk, y_rec, atol=1e-10, rtol=1e-10)

    y_rec.square().mean().backward()
    y_chk.square().mean().backward()
    torch.testing.assert_close(x_chk.grad, x_rec.grad, atol=1e-10, rtol=1e-10)
    for (name, p_rec), (_, p_chk) in zip(rec_block.named_parameters(), chk_block.named_parameters()):
        torch.testing.assert_close(p_chk.grad, p_rec.grad, atol=1e-10, rtol=1e-10, msg=name)


def test_gradient_flow():
    block = gdn.GatedDeltaNetBlock(16, 4)
    out = block(torch.randn(2, 7, 16))
    assert out.shape == (2, 7, 16)
    out.square().mean().backward()
    for name, param in block.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name


def test_module_gates():
    block = gdn.GatedDeltaNetBlock(16, 4)
    captured = []
    handles = [proj.register_forward_hook(lambda module, args, output: captured.append(output))
               for proj in (block.alpha_proj, block.beta_proj)]
    try:
        block(torch.randn(2, 7, 16))
    finally:
        for handle in handles:
            handle.remove()
    assert len(captured) == 2
    for logits in captured:
        assert logits.shape == (2, 7, 4)
        assert ((logits.sigmoid() > 0) & (logits.sigmoid() < 1)).all()


def test_short_conv_disabled_by_default():
    block = gdn.GatedDeltaNetBlock(16, 4)
    assert block.conv_kernel_size == 0
    assert not any("conv" in name for name, _ in block.named_parameters())
    plain = gdn.GatedDeltaNetBlock(16, 4)
    plain.load_state_dict(block.state_dict())
    x = torch.randn(2, 7, 16)
    torch.testing.assert_close(block(x), plain(x))


def test_short_conv_matches_manual_depthwise():
    torch.manual_seed(3)
    block = gdn.GatedDeltaNetBlock(8, 2, conv_kernel_size=3).double()
    y = torch.randn(2, 5, 8, dtype=torch.float64)
    actual = block._apply_short_conv(block.q_conv, y)
    weight = block.q_conv.weight.detach()[:, 0, :]  # (D, W)
    bias = block.q_conv.bias.detach()
    padded = torch.nn.functional.pad(y, (0, 0, 2, 0))
    manual = torch.stack([
        sum(weight[:, w] * padded[:, t + w, :] for w in range(3)) + bias
        for t in range(5)], dim=1)
    torch.testing.assert_close(actual, torch.nn.functional.silu(manual),
                                 atol=1e-12, rtol=1e-12)


def test_short_conv_is_causal_and_flows_gradients():
    block = gdn.GatedDeltaNetBlock(16, 4, conv_kernel_size=4)
    x = torch.randn(2, 7, 16)
    altered = x.clone()
    altered[:, 4:] = torch.randn_like(altered[:, 4:])
    torch.testing.assert_close(block(x)[:, :4], block(altered)[:, :4])
    out = block(x)
    assert out.shape == (2, 7, 16)
    out.square().mean().backward()
    for name, param in block.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name


def test_short_conv_kernel_validation():
    with pytest.raises(ValueError):
        gdn.GatedDeltaNetBlock(16, 4, conv_kernel_size=-1)
    one = gdn.GatedDeltaNetBlock(16, 4, conv_kernel_size=1)
    assert one(torch.randn(1, 3, 16)).shape == (1, 3, 16)


def test_recall_data():
    cfg = RecallConfig()
    tokens, target = make_batch(128, cfg, torch.Generator().manual_seed(cfg.seed))
    assert tokens.dtype == target.dtype == torch.long
    assert tokens.shape == (128, 17)
    keys, values = tokens[:, :-1:2], tokens[:, 1::2] - cfg.n_keys
    assert ((keys >= 0) & (keys < cfg.n_keys)).all()
    assert ((values >= 0) & (values < cfg.n_values)).all()
    assert (keys.sort(dim=1).values.diff(dim=1) > 0).all()
    matches = keys == tokens[:, -1:]
    assert (matches.sum(dim=1) == 1).all()
    assert torch.equal(values[matches], target)


def test_attention_is_causal():
    block = CausalAttentionBlock(16, 4).eval()
    x = torch.randn(2, 7, 16)
    altered = x.clone()
    altered[:, 4:] = torch.randn_like(altered[:, 4:])
    torch.testing.assert_close(block(x)[:, :4], block(altered)[:, :4])


def test_empty_sequence():
    q = torch.empty(2, 3, 0, 4)
    v = torch.empty(2, 3, 0, 6)
    out, state = gdn.gated_delta_recurrent(q, q, v, torch.empty(2, 3, 0), torch.empty(2, 3, 0))
    assert out.shape == (2, 3, 0, 6)
    assert torch.equal(state, torch.zeros(2, 3, 4, 6))
