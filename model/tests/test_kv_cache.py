import torch

from model.lm import VelaLM


def test_cached_incremental_logits_match_full_context():
    torch.manual_seed(0)
    model = VelaLM(vocab_size=32, d_model=16, n_layers=2, n_heads=4, d_ff=32, max_seq_len=8, dropout=0.0).eval()
    tokens = torch.tensor([[2, 4, 6, 8]])

    _, full_logits = model(tokens)
    _, _, cache = model(tokens[:, :3], use_cache=True)
    _, cached_logits, _ = model(tokens[:, 3:], past_key_values=cache, use_cache=True)

    assert torch.allclose(cached_logits[:, -1], full_logits[:, -1], atol=1e-6)
