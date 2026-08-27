import torch

from model.lm import VelaLM
from inference.generate import (
    generate,
    repetition_penalty_filter,
    top_k_filter,
    top_p_filter,
)

torch.manual_seed(0)
model = VelaLM(vocab_size=50, d_model=32, n_layers=2, n_heads=4, max_seq_len=16, dropout=0.1)
prompt = torch.randint(0, 50, (1, 5))

# Test 1: filters are no-ops when disabled
logits = torch.tensor([[1.0, 5.0, 2.0, 4.0, 0.0]])
assert top_k_filter(logits, 0).equal(logits)
assert top_p_filter(logits, 1.0).equal(logits)
assert (top_k_filter(logits, 2) != float("-inf")).sum().item() == 2
print("OK: filters disabled")

# Test 2: top_p keeps the nucleus and scatters back to the original token order
kept = (top_p_filter(logits, 0.9) != float("-inf")).squeeze().tolist()
assert kept[1] and kept[3] and not kept[4]
print("OK: top_p ordering")

# Test 3: generation past max_seq_len must not trip the model's length assert
out = generate(model, torch.randint(0, 50, (2, 10)), max_new_tokens=30, do_sample=False)
assert out.shape == (2, 40)
print("OK: context longer than max_seq_len")

# Test 4: greedy is deterministic, and temperature=0 falls back to it
a = generate(model, prompt, max_new_tokens=8, do_sample=False)
assert a.equal(generate(model, prompt, max_new_tokens=8, do_sample=False))
assert a.equal(generate(model, prompt, max_new_tokens=8, temperature=0.0))
print("OK: greedy / temperature=0")


class _StopEarly(torch.nn.Module):
    """Row 0 emits EOS immediately; row 1 emits it on the third step."""

    max_seq_len = 16

    def __init__(self):
        super().__init__()
        self.step = 0

    def forward(self, x):
        batch, seq_len = x.shape
        logits = torch.zeros(batch, seq_len, 50)
        self.step += 1
        logits[0, -1, 7] = 100.0
        logits[1, -1, 7 if self.step >= 3 else 9] = 100.0
        return None, logits


# Test 5: a sequence that finishes early is padded, not filled with garbage
out = generate(
    _StopEarly(),
    torch.zeros(2, 2, dtype=torch.long),
    max_new_tokens=10,
    do_sample=False,
    eos_token_id=7,
    pad_token_id=0,
)
assert out[0].tolist() == [0, 0, 7, 0, 0]
assert out[1].tolist() == [0, 0, 9, 9, 7]
print("OK: per-sequence EOS")

# Test 6: generate must not leave a training model in eval mode
model.train()
generate(model, prompt, max_new_tokens=2)
assert model.training
print("OK: training mode restored")

# Test 7: repetition penalty moves seen tokens down, in both sign directions
seen_logits = torch.tensor([[2.0, -3.0, 0.5, 1.0]])
seen = torch.tensor([[0, 1]])
penalised = repetition_penalty_filter(seen_logits, seen, 1.2)
assert penalised[0, 0] < seen_logits[0, 0]           # positive is divided
assert penalised[0, 1] < seen_logits[0, 1]           # negative is multiplied
assert penalised[0, 2] == seen_logits[0, 2]          # unseen untouched
assert torch.equal(repetition_penalty_filter(seen_logits, seen, 1.0), seen_logits)
print("OK: repetition penalty direction")


class _Repeater(torch.nn.Module):
    """Always wants token 3, so greedy decoding loops on it forever."""

    max_seq_len = 16

    def forward(self, x):
        batch, seq_len = x.shape
        logits = torch.zeros(batch, seq_len, 8)
        logits[:, -1, 3] = 10.0
        logits[:, -1, 5] = 9.0
        return None, logits


# Test 8: without a penalty greedy repeats; with one it moves on
prompt_ids = torch.zeros(1, 2, dtype=torch.long)
looped = generate(_Repeater(), prompt_ids, max_new_tokens=6, do_sample=False)[0, 2:]
assert looped.tolist() == [3] * 6, looped.tolist()

broken = generate(
    _Repeater(), prompt_ids, max_new_tokens=6, do_sample=False, repetition_penalty=2.0
)[0, 2:]
assert broken.tolist()[0] == 3
assert len(set(broken.tolist())) > 1, broken.tolist()
print(f"OK: penalty breaks the loop ({looped.tolist()} -> {broken.tolist()})")

print("\nAll tests passed.")
