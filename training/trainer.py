"""
training/trainer.py — Training loop for VelaLM.

Handles the full training lifecycle: optimizer setup, learning rate scheduling,
gradient accumulation, checkpointing, and evaluation.
"""

import math
import os
import time
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from training.config import TrainingConfig

# TODO: Support multi-GPU training with DistributedDataParallel (DDP)
# TODO: Add gradient checkpointing for memory-constrained runs
# TODO: Add early stopping based on validation loss

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def resolve_device(requested: str) -> torch.device:
    """
    Pick a usable device.

    The config defaults to "cuda", but v0.1 is meant to run on CPU, so fall back
    instead of crashing on a machine without a GPU.

    Args:
        requested: Device string from the config.

    Returns:
        A torch.device that actually exists on this machine.
    """
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("[trainer] CUDA not available, falling back to CPU")
        return torch.device("cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        print("[trainer] MPS not available, falling back to CPU")
        return torch.device("cpu")
    return torch.device(requested)


class Trainer:
    """Manages the VelaLM training loop."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        config: TrainingConfig,
        val_loader: Optional[DataLoader] = None,
    ):
        """
        Initialize the trainer.

        Args:
            model: The VelaLM model to train.
            train_loader: DataLoader for training data.
            config: TrainingConfig with hyperparameters.
            val_loader: Optional DataLoader for validation.
        """
        self.config = config
        self.device = resolve_device(config.device)

        # TF32 uses tensor cores for float32 matmuls on Ampere-and-newer CUDA GPUs.
        # It does not change CPU behavior and can be disabled for strict comparisons.
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = config.allow_tf32
            torch.backends.cudnn.allow_tf32 = config.allow_tf32

        torch.manual_seed(config.seed)

        self._checkpoint_model = model.to(self.device)
        self.model = self._checkpoint_model
        if config.use_compile:
            if not hasattr(torch, "compile"):
                raise ValueError("torch.compile is unavailable in this PyTorch build.")
            self.model = torch.compile(
                self.model, backend=config.compile_backend, mode=config.compile_mode
            )
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.global_step = 0

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

        # Autocast only pays off on CUDA; a GradScaler is only needed for the
        # fp16 range, since bf16 has the same exponent range as fp32.
        self.amp_dtype = DTYPES.get(config.dtype, torch.bfloat16)
        self.use_amp = config.use_amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(
            self.device.type, enabled=self.use_amp and self.amp_dtype is torch.float16
        )

        self._wandb = self._init_wandb()

    # -- setup ---------------------------------------------------------------

    def _init_wandb(self):
        """Return a live wandb run, or None when logging is off or wandb is missing."""
        if not self.config.wandb_project:
            return None
        try:
            import wandb
        except ImportError:
            print("[trainer] wandb_project is set but wandb is not installed, skipping")
            return None

        wandb.init(
            project=self.config.wandb_project,
            name=self.config.wandb_run_name,
            config=vars(self.config),
        )
        return wandb

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """
        Construct the optimizer.

        Weight decay applies to matrices only. Biases, LayerNorm gains and
        embeddings are 1-D and decaying them costs quality for no benefit.

        Returns:
            Configured AdamW optimizer.
        """
        decay, no_decay = [], []
        for param in self.model.parameters():
            if not param.requires_grad:
                continue
            (decay if param.dim() >= 2 else no_decay).append(param)

        groups = [
            {"params": decay, "weight_decay": self.config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

        # Fused AdamW is a large win on CUDA and unavailable elsewhere.
        fused = self.device.type == "cuda"
        return torch.optim.AdamW(
            groups,
            lr=self.config.learning_rate,
            betas=(self.config.beta1, self.config.beta2),
            eps=self.config.eps,
            fused=fused,
        )

    def _build_scheduler(self) -> torch.optim.lr_scheduler.LambdaLR:
        """
        Construct the learning rate scheduler: linear warmup, then cosine decay
        to min_lr, then flat at min_lr.

        Returns:
            LambdaLR wrapping that schedule.
        """
        cfg = self.config
        min_ratio = cfg.min_lr / cfg.learning_rate if cfg.learning_rate else 0.0

        def lr_lambda(step: int) -> float:
            if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
                return (step + 1) / cfg.warmup_steps
            if step >= cfg.lr_decay_steps:
                return min_ratio

            span = max(1, cfg.lr_decay_steps - cfg.warmup_steps)
            progress = (step - cfg.warmup_steps) / span
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    # -- training ------------------------------------------------------------

    def train_step(self, batch: dict) -> float:
        """
        Run forward and backward on one micro-batch.

        The loss is divided by gradient_accumulation_steps so that the gradients
        summed across a full accumulation cycle match a single large batch.
        Clipping and the optimizer step happen in `_optimizer_step`, once per
        cycle rather than once per micro-batch.

        Args:
            batch: Dict with 'input_ids', 'labels' and optional 'attention_mask'.

        Returns:
            The unscaled loss value for this micro-batch.
        """
        self.model.train()

        input_ids = batch["input_ids"].to(self.device, non_blocking=True)
        labels = batch["labels"].to(self.device, non_blocking=True)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device, non_blocking=True)

        with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            loss, _ = self.model(input_ids, attention_mask=attention_mask, labels=labels)

        self.scaler.scale(loss / self.config.gradient_accumulation_steps).backward()
        return loss.item()

    def _optimizer_step(self) -> float:
        """
        Clip gradients, step the optimizer and scheduler, and reset gradients.

        Returns:
            The global gradient norm before clipping.
        """
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.grad_clip
        )

        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        return float(grad_norm)

    def evaluate(self) -> dict:
        """
        Run evaluation on the validation set.

        Returns:
            Dict with 'val_loss' and 'perplexity'. Empty if there is no val_loader.
        """
        if self.val_loader is None:
            return {}
        return self.evaluate_on(self.val_loader)

    @torch.no_grad()
    def evaluate_on(self, loader: DataLoader) -> dict:
        """
        Compute mean loss and perplexity over any loader.

        Args:
            loader: DataLoader yielding the same batch dicts as training.

        Returns:
            Dict with 'val_loss' and 'perplexity'; empty if the loader is empty.
        """
        self.model.eval()
        total_loss, n_batches = 0.0, 0
        limit = getattr(self.config, "max_eval_batches", None) or None

        for batch in loader:
            if limit is not None and n_batches >= limit:
                break

            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device, non_blocking=True)

            with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                loss, _ = self.model(input_ids, attention_mask=attention_mask, labels=labels)

            total_loss += loss.item()
            n_batches += 1

        self.model.train()
        if n_batches == 0:
            return {}

        val_loss = total_loss / n_batches
        # Perplexity overflows float for an untrained model; cap it rather than
        # writing inf into the logs.
        return {"val_loss": val_loss, "perplexity": math.exp(min(val_loss, 20.0))}

    def train(self) -> None:
        """
        Run the full training loop.

        Iterates until max_steps optimizer steps (or num_epochs epochs, whichever
        comes first), logging, evaluating and checkpointing at the configured
        intervals. One step means one full gradient accumulation cycle.
        """
        cfg = self.config
        accum = max(1, cfg.gradient_accumulation_steps)

        tf32 = self.device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32
        print(f"[trainer] device={self.device} amp={self.use_amp} dtype={cfg.dtype} tf32={tf32}")
        print(f"[trainer] {len(self.train_loader)} batches/epoch, accumulating {accum}")

        self.optimizer.zero_grad(set_to_none=True)

        epoch = 0
        micro_step = 0
        running_loss = 0.0
        running_tokens = 0
        started = time.time()
        last_log = started

        while self.global_step < cfg.max_steps:
            if cfg.num_epochs is not None and epoch >= cfg.num_epochs:
                break

            for batch in self.train_loader:
                running_loss += self.train_step(batch)
                running_tokens += batch["input_ids"].numel()
                micro_step += 1

                if micro_step % accum != 0:
                    continue

                grad_norm = self._optimizer_step()
                self.global_step += 1

                if self.global_step % cfg.log_every_n_steps == 0:
                    avg_loss = running_loss / (accum * cfg.log_every_n_steps)
                    lr = self.scheduler.get_last_lr()[0]
                    elapsed = time.time() - started
                    interval = max(time.time() - last_log, 1e-9)
                    tokens_per_second = running_tokens / interval
                    print(
                        f"step {self.global_step:>6}  loss {avg_loss:.4f}  "
                        f"ppl {math.exp(min(avg_loss, 20.0)):>9.2f}  lr {lr:.2e}  "
                        f"grad {grad_norm:.2f}  {tokens_per_second:.0f} tok/s  {elapsed:.1f}s"
                    )
                    if self._wandb:
                        self._wandb.log(
                            {"train/loss": avg_loss, "train/lr": lr, "train/grad_norm": grad_norm,
                             "train/tokens_per_second": tokens_per_second},
                            step=self.global_step,
                        )
                    running_loss = 0.0
                    running_tokens = 0
                    last_log = time.time()

                if cfg.eval_every_n_steps and self.global_step % cfg.eval_every_n_steps == 0:
                    metrics = self.evaluate()
                    if metrics:
                        print(
                            f"step {self.global_step:>6}  val_loss {metrics['val_loss']:.4f}  "
                            f"val_ppl {metrics['perplexity']:.2f}"
                        )
                        if self._wandb:
                            self._wandb.log(
                                {f"val/{k}": v for k, v in metrics.items()},
                                step=self.global_step,
                            )

                if cfg.save_every_n_steps and self.global_step % cfg.save_every_n_steps == 0:
                    self.save_checkpoint(cfg.checkpoint_dir)

                if self.global_step >= cfg.max_steps:
                    break

            epoch += 1

        self.save_checkpoint(cfg.checkpoint_dir, name="final.pt")
        print(f"[trainer] done after {self.global_step} steps in {time.time() - started:.1f}s")

    # -- checkpoints ---------------------------------------------------------

    def save_checkpoint(self, checkpoint_dir: str, name: Optional[str] = None) -> str:
        """
        Save model weights, optimizer state, and training metadata.

        Args:
            checkpoint_dir: Directory to write the checkpoint.
            name: File name; defaults to step_{global_step}.pt.

        Returns:
            Path to the written checkpoint.
        """
        os.makedirs(checkpoint_dir, exist_ok=True)
        name = name or f"step_{self.global_step}.pt"
        path = os.path.join(checkpoint_dir, name)

        torch.save(
            {
                "model": self._checkpoint_model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict(),
                "global_step": self.global_step,
                "config": vars(self.config),
            },
            path,
        )
        self._rotate_checkpoints(checkpoint_dir)
        return path

    def _rotate_checkpoints(self, checkpoint_dir: str) -> None:
        """Delete the oldest step checkpoints beyond keep_last_n_checkpoints."""
        keep = self.config.keep_last_n_checkpoints
        if not keep or keep <= 0:
            return

        step_files = []
        for name in os.listdir(checkpoint_dir):
            if name.startswith("step_") and name.endswith(".pt"):
                try:
                    step_files.append((int(name[len("step_") : -len(".pt")]), name))
                except ValueError:
                    continue

        for _, name in sorted(step_files)[:-keep]:
            os.remove(os.path.join(checkpoint_dir, name))

    def _check_tying(self, state: dict, path: str) -> None:
        """
        Refuse a checkpoint whose tying does not match the model.

        With tied weights, lm_head.weight and token_emb.weight are the same
        tensor. Loading a checkpoint trained untied would write the embedding,
        then write the separate LM head over the top of it, leaving the model
        using the output matrix for both jobs. Nothing raises and the loss just
        looks bad, so check rather than let it through.
        """
        if not getattr(self._checkpoint_model, "tie_weights", False):
            return

        head = state.get("lm_head.weight")
        emb = state.get("token_emb.weight")
        if head is None or emb is None or head.shape != emb.shape:
            return
        if torch.equal(head, emb):
            return

        raise ValueError(
            f"{path} was trained with untied weights, but this model ties them. "
            "Loading it would silently overwrite the token embedding with the LM "
            "head. Set tie_weights=false in the model config to load it."
        )

    def load_checkpoint(self, checkpoint_path: str, weights_only_model: bool = False) -> None:
        """
        Load a checkpoint and restore training state.

        Args:
            checkpoint_path: Path to the checkpoint file.
            weights_only_model: Restore only the model weights, leaving the
                optimizer, scheduler and step counter untouched. This is what
                fine-tuning wants, since it starts a fresh schedule.
        """
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self._check_tying(ckpt["model"], checkpoint_path)

        missing, unexpected = self._checkpoint_model.load_state_dict(ckpt["model"], strict=False)
        if missing:
            print(f"[trainer] missing keys not restored: {sorted(missing)}")
        if unexpected:
            print(f"[trainer] unexpected keys ignored: {sorted(unexpected)}")

        if weights_only_model:
            return

        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.global_step = ckpt["global_step"]
        print(f"[trainer] resumed from {checkpoint_path} at step {self.global_step}")
