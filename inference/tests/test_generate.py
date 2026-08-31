import torch

from inference.generate import generate, repetition_penalty_filter, top_k_filter, top_p_filter
from model.lm import VelaLM


def make_model():
    torch.manual_seed(0)
    return VelaLM(vocab_size=50, d_model=32, n_layers=2, n_heads=4, max_seq_len=16, dropout=0.1)


def test_filters_when_disabled_and_top_p_ordering():
    logits = torch.tensor([[1.0, 5.0, 2.0, 4.0, 0.0]])
    assert top_k_filter(logits, 0).equal(logits)
    assert top_p_filter(logits, 1.0).equal(logits)
    assert (top_k_filter(logits, 2) != float("-inf")).sum().item() == 2
    kept = (top_p_filter(logits, 0.9) != float("-inf")).squeeze().tolist()
    assert kept[1] and kept[3] and not kept[4]


def test_generation_handles_context_beyond_model_limit():
    out = generate(make_model(), torch.randint(0, 50, (2, 10)), max_new_tokens=30, do_sample=False)
    assert out.shape == (2, 40)


def test_greedy_and_zero_temperature_are_deterministic():
    model = make_model()
    prompt = torch.randint(0, 50, (1, 5))
    greedy = generate(model, prompt, max_new_tokens=8, do_sample=False)
    assert greedy.equal(generate(model, prompt, max_new_tokens=8, do_sample=False))
    assert greedy.equal(generate(model, prompt, max_new_tokens=8, temperature=0.0))


class StopEarly(torch.nn.Module):
    max_seq_len = 16

    def __init__(self):
        super().__init__()
        self.step = 0

    def forward(self, input_ids):
        batch, length = input_ids.shape
        logits = torch.zeros(batch, length, 50)
        self.step += 1
        logits[0, -1, 7] = 100.0
        logits[1, -1, 7 if self.step >= 3 else 9] = 100.0
        return None, logits


def test_finished_sequences_are_padded():
    out = generate(StopEarly(), torch.zeros(2, 2, dtype=torch.long), max_new_tokens=10, do_sample=False, eos_token_id=7, pad_token_id=0)
    assert out[0].tolist() == [0, 0, 7, 0, 0]
    assert out[1].tolist() == [0, 0, 9, 9, 7]


def test_generation_restores_training_mode():
    model = make_model().train()
    generate(model, torch.randint(0, 50, (1, 5)), max_new_tokens=2)
    assert model.training


def test_repetition_penalty_moves_seen_tokens_down():
    logits = torch.tensor([[2.0, -3.0, 0.5, 1.0]])
    seen = torch.tensor([[0, 1]])
    penalised = repetition_penalty_filter(logits, seen, 1.2)
    assert penalised[0, 0] < logits[0, 0]
    assert penalised[0, 1] < logits[0, 1]
    assert penalised[0, 2] == logits[0, 2]
    assert torch.equal(repetition_penalty_filter(logits, seen, 1.0), logits)


class Repeater(torch.nn.Module):
    max_seq_len = 16

    def forward(self, input_ids):
        batch, length = input_ids.shape
        logits = torch.zeros(batch, length, 8)
        logits[:, -1, 3] = 10.0
        logits[:, -1, 5] = 9.0
        return None, logits


def test_repetition_penalty_breaks_greedy_loop():
    prompt = torch.zeros(1, 2, dtype=torch.long)
    looped = generate(Repeater(), prompt, max_new_tokens=6, do_sample=False)[0, 2:]
    broken = generate(Repeater(), prompt, max_new_tokens=6, do_sample=False, repetition_penalty=2.0)[0, 2:]
    assert looped.tolist() == [3] * 6
    assert broken.tolist()[0] == 3
    assert len(set(broken.tolist())) > 1
