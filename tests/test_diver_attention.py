"""DIVER attention keeps dropout during training and disables it for evaluation."""

import pytest
import torch


@pytest.mark.parametrize("flash_attention", [False, True])
def test_attention_is_deterministic_only_in_eval(flash_attention):
    pytest.importorskip("jaxtyping")
    from imindbench.models.diver_components.original_moirai_encoder import (
        GroupedQueryAttention,
    )

    torch.manual_seed(42)
    attention = GroupedQueryAttention(
        dim=16,
        num_heads=4,
        num_groups=2,
        attn_dropout_p=0.5,
        flash_attention=flash_attention,
    )
    x = torch.randn(2, 8, 16)
    mask = torch.ones(2, 8, 8, dtype=torch.bool)
    attention.eval()
    with torch.no_grad():
        first = attention(x, x, x, attn_mask=mask)
        second = attention(x, x, x, attn_mask=mask)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    attention.train()
    first = attention(x, x, x, attn_mask=mask)
    second = attention(x, x, x, attn_mask=mask)
    assert not torch.equal(first, second)
