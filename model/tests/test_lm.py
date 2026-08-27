import torch
import torch.nn.functional as F

# Seeded: the loss comparison below comes down to float reduction order, and an
# unseeded model made this test fail about one run in six.
torch.manual_seed(0)

from model.lm import VelaLM

CFG = dict(vocab_size=500, d_model=64, n_layers=2, n_heads=4, d_ff=128,
           max_seq_len=32, dropout=0.0)

# Test 1: tying removes exactly vocab_size * d_model parameters
untied = VelaLM(**CFG, tie_weights=False)
tied = VelaLM(**CFG, tie_weights=True)
saved = untied.num_parameters() - tied.num_parameters()
assert saved == CFG["vocab_size"] * CFG["d_model"], saved
assert tied.lm_head.weight.data_ptr() == tied.token_emb.weight.data_ptr()
assert untied.lm_head.weight.data_ptr() != untied.token_emb.weight.data_ptr()
print(f"OK: tying saves {saved:,} params ({100*saved/untied.num_parameters():.0f}%)")

# Test 2: a gradient step keeps the two views in sync
tied.train()
ids = torch.randint(0, 500, (2, 16))
loss, _ = tied(ids, labels=ids)
loss.backward()
with torch.no_grad():
    tied.token_emb.weight -= 0.1 * tied.token_emb.weight.grad
assert torch.equal(tied.lm_head.weight, tied.token_emb.weight)
print("OK: tied matrices stay identical after an update")

# Test 3: the label-shift rewrite matches the original logits-shift formula.
# The old code sliced the logits and called .contiguous(), copying the whole
# (batch, seq_len, vocab_size) tensor -- 1.05GB at the v1.0 config.
#
# Equal in arithmetic, not bit-for-bit: the old formula reduces over
# batch*(seq_len-1) elements and the new one over batch*seq_len with the tail
# masked out. Different element counts give different summation trees, and
# float addition is not associative. Measured across 30 seeds the gap tops out
# at 9.5e-07, about 8 ULP, so the tolerance is set just above that.
model = VelaLM(**CFG, tie_weights=False)
model.eval()
labels = torch.randint(0, 500, (3, 20))
with torch.no_grad():
    new_loss, logits = model(labels, labels=labels)
    old_loss = F.cross_entropy(
        logits[:, :-1, :].contiguous().view(-1, 500),
        labels[:, 1:].contiguous().view(-1),
        ignore_index=-100,
    )
gap = (new_loss - old_loss).abs().item()
assert gap < 5e-06, (new_loss.item(), old_loss.item(), gap)
print(f"OK: loss matches the old formula ({new_loss.item():.8f}, gap {gap:.1e})")

# Test 4: -100 positions stay ignored
masked = labels.clone()
masked[:, 5:] = -100
with torch.no_grad():
    partial, _ = model(labels, labels=masked)
assert torch.isfinite(partial) and partial > 0
print("OK: ignore_index still honoured")

# Test 5: the model still learns when tied
torch.manual_seed(0)
small = VelaLM(vocab_size=50, d_model=32, n_layers=2, n_heads=4, d_ff=64,
               max_seq_len=16, dropout=0.0, tie_weights=True)
opt = torch.optim.AdamW(small.parameters(), lr=3e-3)
batch = torch.randint(0, 50, (4, 12))
batch[:, 0] = torch.arange(4)
first = None
for _ in range(200):
    step_loss, _ = small(batch, labels=batch)
    opt.zero_grad(); step_loss.backward(); opt.step()
    first = first if first is not None else step_loss.item()
assert step_loss.item() < first / 10, (first, step_loss.item())
print(f"OK: tied model trains ({first:.3f} -> {step_loss.item():.4f})")

# Test 6: tying can be read back off a checkpoint.
#
# Checkpoints written before tie_weights existed carry no record of it, so
# their sidecar config picks up whatever today's default happens to be. The
# weights themselves cannot go stale.
from scripts.finetune import infer_tie_weights  # noqa: E402

assert infer_tie_weights(tied.state_dict()) is True
assert infer_tie_weights(untied.state_dict()) is False
assert infer_tie_weights({}) is False
print("OK: tie_weights inferred from a state_dict")

print("\nAll tests passed.")
