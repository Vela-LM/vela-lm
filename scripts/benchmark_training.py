"""Measure real VelaLM training throughput without writing checkpoints."""

import argparse
import time

import torch

from data.dataset import build_pretraining_dataloader
from data.encoder import Encoder
from model.lm import VelaLM
from training.config import build_configs
from training.trainer import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark VelaLM training throughput.")
    parser.add_argument("--config", required=True, help="Training JSON config.")
    parser.add_argument("--steps", type=int, default=20, help="Measured optimizer steps.")
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--num-workers", type=int, help="Override DataLoader worker count.")
    parser.add_argument("--batch-size", type=int, help="Override training batch size.")
    parser.add_argument("--compile", action="store_true", help="Benchmark torch.compile for the model.")
    parser.add_argument("--compile-backend", help="torch.compile backend override.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_cfg, train_cfg, data_cfg = build_configs(args.config)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for a representative GPU benchmark.")
    if args.steps < 1 or args.warmup_steps < 0:
        raise SystemExit("--steps must be positive and --warmup-steps must not be negative.")
    if args.num_workers is not None:
        train_cfg.num_workers = args.num_workers
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    if args.compile:
        train_cfg.use_compile = True
    if args.compile_backend:
        train_cfg.compile_backend = args.compile_backend

    encoder = Encoder.from_file(data_cfg.tokenizer_path)
    model_cfg.vocab_size = encoder.vocab_size
    loader = build_pretraining_dataloader(
        data_cfg.train_data_path,
        encoder,
        seq_len=train_cfg.seq_len,
        batch_size=train_cfg.batch_size,
        num_workers=train_cfg.num_workers,
        pin_memory=train_cfg.pin_memory,
        persistent_workers=train_cfg.persistent_workers,
        prefetch_factor=train_cfg.prefetch_factor,
        drop_last=True,
    )
    model = VelaLM(
        vocab_size=model_cfg.vocab_size, d_model=model_cfg.d_model,
        n_layers=model_cfg.n_layers, n_heads=model_cfg.n_heads, d_ff=model_cfg.d_ff,
        max_seq_len=model_cfg.max_seq_len, dropout=model_cfg.dropout, bias=model_cfg.bias,
        norm_eps=model_cfg.norm_eps, tie_weights=model_cfg.tie_weights,
    )
    trainer = Trainer(model, loader, train_cfg)
    trainer.optimizer.zero_grad(set_to_none=True)
    iterator = iter(loader)
    timings = {"data": 0.0, "forward_backward": 0.0, "optimizer": 0.0}

    def step(measure: bool = False) -> None:
        nonlocal iterator
        for _ in range(train_cfg.gradient_accumulation_steps):
            if measure:
                torch.cuda.synchronize()
                started = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            if measure:
                torch.cuda.synchronize()
                timings["data"] += time.perf_counter() - started
                started = time.perf_counter()
            trainer.train_step(batch)
            if measure:
                torch.cuda.synchronize()
                timings["forward_backward"] += time.perf_counter() - started
        if measure:
            started = time.perf_counter()
        trainer._optimizer_step()
        if measure:
            torch.cuda.synchronize()
            timings["optimizer"] += time.perf_counter() - started

    for _ in range(args.warmup_steps):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for _ in range(args.steps):
        step(measure=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    tokens = args.steps * train_cfg.batch_size * train_cfg.seq_len * train_cfg.gradient_accumulation_steps
    print(
        f"benchmark device={torch.cuda.get_device_name()} workers={train_cfg.num_workers} "
        f"batch={train_cfg.batch_size} seq_len={train_cfg.seq_len} amp={train_cfg.dtype} "
        f"compile={train_cfg.use_compile}:{train_cfg.compile_backend} "
        f"steps={args.steps} elapsed={elapsed:.2f}s tok/s={tokens / elapsed:.0f} "
        f"peak_vram_gb={torch.cuda.max_memory_allocated() / 2**30:.2f} "
        f"data={timings['data'] / elapsed:.1%} forward_backward={timings['forward_backward'] / elapsed:.1%} "
        f"optimizer={timings['optimizer'] / elapsed:.1%}"
    )


if __name__ == "__main__":
    main()
