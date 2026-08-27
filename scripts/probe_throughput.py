"""
scripts/probe_throughput.py — Measure real training throughput and VRAM.

Sizing a run from an estimate has been wrong every time on this project, and
getting it wrong is expensive in a specific way: the LR schedule decays to
min_lr over max_steps, so a run cut short by a bad estimate stops with the
learning rate still high and lands worse than a shorter run that decayed
properly. This measures tok/s and peak VRAM per batch size on the real model,
so max_steps can be derived rather than guessed.

Batches are synthetic random token IDs. Throughput does not depend on token
values, so this runs without waiting for a corpus to be encoded.

Usage:
    python -m scripts.probe_throughput --config configs/v0.3-vi.json
    python -m scripts.probe_throughput --config configs/v0.3-vi.json \
        --batch-sizes 8 16 24 32 --budget-hours 5.5
"""

import argparse
import time

import torch

from model.lm import VelaLM
from training.config import build_configs

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Measure training throughput and VRAM.")
    parser.add_argument("--config", type=str, required=True, help="Path to the run's JSON config.")
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[8, 16, 24, 32], help="Batch sizes to try."
    )
    parser.add_argument("--warmup-steps", type=int, default=5, help="Unmeasured steps first.")
    parser.add_argument("--measure-steps", type=int, default=20, help="Measured steps.")
    parser.add_argument(
        "--budget-hours",
        type=float,
        default=None,
        help="If given, report how many tokens and steps fit in this many hours.",
    )
    return parser.parse_args()


def build_optimizer(model: torch.nn.Module, lr: float) -> torch.optim.Optimizer:
    """Mirror Trainer._build_optimizer so the measurement matches the real run."""
    decay, no_decay = [], []
    for param in model.parameters():
        if param.requires_grad:
            (decay if param.dim() >= 2 else no_decay).append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        fused=torch.cuda.is_available(),
    )


def measure(model, vocab_size, batch_size, seq_len, amp_dtype, use_amp, lr, warmup, steps):
    """
    Time one batch size end to end.

    Returns:
        Dict of results, or a dict with "oom" set if the batch did not fit.
    """
    device = next(model.parameters()).device
    torch.cuda.reset_peak_memory_stats(device)
    optimizer = build_optimizer(model, lr)

    # One fixed batch: re-randomising every step would time the RNG too.
    ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device, dtype=torch.long)

    def one_step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            loss, _ = model(ids, labels=ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    try:
        for _ in range(warmup):
            one_step()
        torch.cuda.synchronize(device)

        started = time.perf_counter()
        for _ in range(steps):
            one_step()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
    except torch.cuda.OutOfMemoryError:
        del optimizer, ids
        torch.cuda.empty_cache()
        return {"oom": True}

    tokens = batch_size * seq_len * steps
    peak = torch.cuda.max_memory_allocated(device) / 1024**3
    reserved = torch.cuda.max_memory_reserved(device) / 1024**3
    del optimizer, ids
    torch.cuda.empty_cache()
    return {
        "oom": False,
        "tok_s": tokens / elapsed,
        "step_s": elapsed / steps,
        "peak_gb": peak,
        "reserved_gb": reserved,
    }


def main() -> None:
    """Build the model and time each requested batch size."""
    args = parse_args()
    model_cfg, train_cfg, _ = build_configs(args.config)

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA device; this probe measures the training GPU.")

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = VelaLM(
        vocab_size=model_cfg.vocab_size,
        d_model=model_cfg.d_model,
        n_layers=model_cfg.n_layers,
        n_heads=model_cfg.n_heads,
        d_ff=model_cfg.d_ff,
        max_seq_len=model_cfg.max_seq_len,
        dropout=model_cfg.dropout,
        bias=model_cfg.bias,
        norm_eps=model_cfg.norm_eps,
        tie_weights=model_cfg.tie_weights,
    ).to(device)
    n_params = model.num_parameters()
    # Tied weights are one tensor counted once by parameters(); report both so
    # the Chinchilla arithmetic downstream uses the right number.
    print(f"[probe] {torch.cuda.get_device_name(device)}")
    print(f"[probe] params      : {n_params:,}")
    print(f"[probe] seq_len     : {train_cfg.seq_len}")
    print(f"[probe] amp         : {train_cfg.use_amp} / {train_cfg.dtype}")
    free, total = torch.cuda.mem_get_info(device)
    print(f"[probe] VRAM free   : {free/1024**3:.2f} / {total/1024**3:.2f} GB")
    print()

    amp_dtype = DTYPES.get(train_cfg.dtype, torch.bfloat16)
    header = f"{'batch':>6} {'tok/s':>12} {'s/step':>9} {'peak GB':>9} {'reserved':>9}"
    print(header)
    print("-" * len(header))

    results = {}
    for batch_size in args.batch_sizes:
        r = measure(
            model,
            model_cfg.vocab_size,
            batch_size,
            train_cfg.seq_len,
            amp_dtype,
            train_cfg.use_amp,
            train_cfg.learning_rate,
            args.warmup_steps,
            args.measure_steps,
        )
        if r["oom"]:
            print(f"{batch_size:>6} {'OOM':>12}")
            continue
        results[batch_size] = r
        print(
            f"{batch_size:>6} {r['tok_s']:>12,.0f} {r['step_s']:>9.3f} "
            f"{r['peak_gb']:>9.2f} {r['reserved_gb']:>9.2f}"
        )

    if not results:
        raise SystemExit("Every batch size ran out of memory.")

    best = max(results, key=lambda b: results[b]["tok_s"])
    print(f"\n[probe] nhanh nhat: batch {best} @ {results[best]['tok_s']:,.0f} tok/s")
    tflops = 6 * n_params * results[best]["tok_s"] / 1e12
    print(f"[probe] ~{tflops:.1f} TFLOPS (6ND)")

    if args.budget_hours:
        tok_s = results[best]["tok_s"]
        tokens = tok_s * args.budget_hours * 3600
        steps = tokens / (best * train_cfg.seq_len)
        print(
            f"\n[probe] trong {args.budget_hours}h @ batch {best}: "
            f"{tokens/1e9:.2f}B tokens, {steps:,.0f} steps"
        )
        print(f"[probe] Chinchilla cho {n_params/1e6:.0f}M params: {n_params*20/1e9:.2f}B tokens")


if __name__ == "__main__":
    main()
