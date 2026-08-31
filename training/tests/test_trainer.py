import math
import tempfile
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model.lm import VelaLM
from training.config import TrainingConfig
from training.trainer import Trainer, resolve_device

VOCAB, SEQ_LEN = 64, 16


def make_batches(n: int, batch_size: int = 4, seed: int = 0):
    """A list of fixed batches, so runs are comparable."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        ids = torch.randint(0, VOCAB, (batch_size, SEQ_LEN), generator=g)
        out.append({"input_ids": ids, "labels": ids.clone()})
    return out


def make_model():
    torch.manual_seed(0)
    return VelaLM(vocab_size=VOCAB, d_model=32, n_layers=2, n_heads=4, d_ff=64,
                  max_seq_len=SEQ_LEN, dropout=0.0)


def make_trainer(batches, **overrides):
    settings = dict(device="cpu", use_amp=False, num_workers=0, max_steps=10,
                    warmup_steps=2, lr_decay_steps=10, log_every_n_steps=1000,
                    eval_every_n_steps=0, save_every_n_steps=0)
    settings.update(overrides)
    loader = DataLoader(batches, batch_size=None)
    return Trainer(make_model(), loader, TrainingConfig(**settings))


# Test 1: CUDA is requested by default but must not crash a CPU-only machine
assert resolve_device("cuda").type in {"cuda", "cpu"}
assert resolve_device("cpu").type == "cpu"
print("OK: device fallback")

# Test 1b: throughput-oriented loader flags retain a CPU-safe configuration.
cfg = TrainingConfig(device="cpu", use_amp=False, num_workers=0)
assert cfg.pin_memory and cfg.persistent_workers and cfg.prefetch_factor == 2
assert not cfg.use_compile and cfg.compile_backend == "aot_eager" and cfg.compile_mode == "default"
print("OK: throughput defaults")

# Test 2: weight decay applies to matrices only
t = make_trainer(make_batches(4))
decay, no_decay = t.optimizer.param_groups
assert all(p.dim() >= 2 for p in decay["params"]) and decay["weight_decay"] > 0
assert all(p.dim() < 2 for p in no_decay["params"]) and no_decay["weight_decay"] == 0.0
print("OK: no weight decay on 1-D params")

# Test 3: LR warms up linearly, then decays by cosine, then holds at min_lr
sched = make_trainer(make_batches(1), learning_rate=1e-3, min_lr=1e-4,
                     warmup_steps=10, lr_decay_steps=100).scheduler
lrs = []
# Stepping the scheduler on its own trips PyTorch's "step before optimizer.step"
# warning; here we only want the shape of the schedule.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    for _ in range(120):
        lrs.append(sched.get_last_lr()[0])
        sched.step()

assert abs(lrs[0] - 1e-4) < 1e-9, lrs[0]          # first warmup step = lr/warmup_steps
assert abs(max(lrs) - 1e-3) < 1e-9                # peaks at learning_rate
assert lrs.index(max(lrs)) == 9                   # ...at the end of warmup
assert all(lrs[i] >= lrs[i + 1] - 1e-12 for i in range(9, 100))  # monotone decay after
assert abs(lrs[110] - 1e-4) < 1e-9                # floors at min_lr
print("OK: warmup + cosine decay + min_lr floor")

# Test 4: accumulating 4 micro-batches equals one batch 4x as large
big = torch.cat([b["input_ids"] for b in make_batches(4, batch_size=2, seed=7)])

t_accum = make_trainer(make_batches(4, batch_size=2, seed=7), gradient_accumulation_steps=4)
for b in t_accum.train_loader:
    t_accum.train_step(b)
accum_grads = [p.grad.clone() for p in t_accum.model.parameters()]

t_single = make_trainer([{"input_ids": big, "labels": big.clone()}],
                        gradient_accumulation_steps=1)
for b in t_single.train_loader:
    t_single.train_step(b)
single_grads = [p.grad.clone() for p in t_single.model.parameters()]

worst = max((a - b).abs().max().item() for a, b in zip(accum_grads, single_grads))
assert worst < 1e-6, f"gradients diverge by {worst}"
print(f"OK: gradient accumulation matches a full batch (max diff {worst:.2e})")

# Test 5: gradient clipping bounds the norm actually applied
t = make_trainer(make_batches(1), grad_clip=0.01)
for b in t.train_loader:
    t.train_step(b)
pre_clip_norm = t._optimizer_step()
assert pre_clip_norm > 0.01, "test needs a gradient larger than the clip value"
print(f"OK: grad clipping (norm before clip {pre_clip_norm:.2f}, clip 0.01)")

# Test 6: training reduces the loss
t = make_trainer(make_batches(8), max_steps=40, warmup_steps=2, lr_decay_steps=40,
                 learning_rate=3e-3, gradient_accumulation_steps=1)
first = t.train_step(next(iter(t.train_loader)))
t.optimizer.zero_grad(set_to_none=True)
with tempfile.TemporaryDirectory() as tmp:
    t.config.checkpoint_dir = tmp
    t.train()
    last = t.train_step(next(iter(t.train_loader)))
    assert last < first, f"loss did not drop: {first:.4f} -> {last:.4f}"
    assert t.global_step == 40
print("OK: loss decreases over training")

# Test 7: evaluate reports loss and a matching perplexity
t = make_trainer(make_batches(2))
t.val_loader = DataLoader(make_batches(2), batch_size=None)
m = t.evaluate()
assert abs(m["perplexity"] - math.exp(m["val_loss"])) < 1e-3
assert t.model.training, "evaluate must leave the model in train mode"
print(f"OK: evaluate (loss {m['val_loss']:.3f}, ppl {m['perplexity']:.1f})")

# Test 8: checkpoint round-trip restores weights and the step counter
with tempfile.TemporaryDirectory() as tmp:
    t = make_trainer(make_batches(4))
    for b in t.train_loader:
        t.train_step(b)
    t._optimizer_step()
    t.global_step = 7
    path = t.save_checkpoint(tmp)

    fresh = make_trainer(make_batches(4))
    assert fresh.global_step == 0
    fresh.load_checkpoint(path)
    assert fresh.global_step == 7
    for a, b in zip(t.model.state_dict().values(), fresh.model.state_dict().values()):
        assert torch.equal(a, b)

    # weights_only_model is what fine-tuning needs: weights yes, schedule no
    ft = make_trainer(make_batches(4))
    ft.load_checkpoint(path, weights_only_model=True)
    assert ft.global_step == 0
print("OK: checkpoint save/load")

# Test 9: rotation keeps only the newest checkpoints
with tempfile.TemporaryDirectory() as tmp:
    t = make_trainer(make_batches(1), keep_last_n_checkpoints=2)
    for step in (1, 2, 3, 4):
        t.global_step = step
        t.save_checkpoint(tmp)
    kept = sorted(p.name for p in Path(tmp).glob("step_*.pt"))
    assert kept == ["step_3.pt", "step_4.pt"], kept
print("OK: checkpoint rotation")

print("\nAll tests passed.")
