import torch

from inference.generate import generate, generate_stream


class FixedModel(torch.nn.Module):
    max_seq_len = 8

    def forward(self, input_ids):
        batch, length = input_ids.shape
        logits = torch.zeros(batch, length, 6)
        logits[:, -1, 4] = 4.0
        logits[:, -1, 5] = 3.0
        return None, logits


def test_trace_callback_does_not_change_greedy_output():
    prompt = torch.tensor([[1, 2]])
    model = FixedModel()
    plain = generate(model, prompt, max_new_tokens=3, do_sample=False)
    events = []
    traced = generate(
        model, prompt, max_new_tokens=3, do_sample=False,
        on_step=events.append, trace_top_n=2,
    )
    assert traced.equal(plain)
    assert len(events) == 3
    assert events[0]["token_ids"].item() == 4
    assert events[0]["top_token_ids"].tolist() == [[4, 5]]
    assert events[0]["probabilities_selected"].item() > 0.69


def test_stream_matches_generate_and_reports_steps():
    prompt = torch.tensor([[1, 2]])
    model = FixedModel()

    events = list(generate_stream(model, prompt, max_new_tokens=3, do_sample=False, trace_top_n=2))

    assert len(events) == 3
    assert [trace["step"] for _, trace in events] == [0, 1, 2]
    assert events[-1][0].equal(generate(model, prompt, max_new_tokens=3, do_sample=False))
    assert events[0][1]["top_token_ids"].tolist() == [[4, 5]]


def test_seeded_sampling_is_reproducible():
    prompt = torch.tensor([[1, 2]])
    settings = {"max_new_tokens": 6, "temperature": 0.8, "top_k": 0, "top_p": 1.0}

    first = generate(FixedModel(), prompt, generator=torch.Generator().manual_seed(42), **settings)
    second = generate(FixedModel(), prompt, generator=torch.Generator().manual_seed(42), **settings)

    assert first.equal(second)
