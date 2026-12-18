"""Single-GPU Isaac-GR00T adapter. Run in the training environment, never in Isaac Sim."""

import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from gear_sonic.scripts.grail_finetune import TrainingRGB, launch
from gear_sonic.utils.mujoco_sim import gemini336l


class FrameStream(IterableDataset):
    """Resume at a consumed batch boundary, irrespective of the loader's prefetch queue.

    GR00T already partitions the valid 40-frame starts into shuffled shards. Walk
    those shards once per pass. Each worker reads its own stripe of the schedule.
    Skipping completed shards requires only their lengths, never video decoding.
    """

    def __init__(self, dataset, seed, batch, consumed):
        self.dataset = dataset
        self.seed = seed
        self.batch = batch
        self.consumed = consumed

    def __iter__(self):
        worker = get_worker_info()
        count, index = (worker.num_workers, worker.id) if worker else (1, 0)
        # DataLoader always dispatches the first resumed batch to worker zero.
        stripe = (index + self.consumed) % count
        skip = ((self.consumed + count - 1 - stripe) // count) * self.batch
        epoch = 0
        while True:
            order = np.random.default_rng([self.seed, epoch]).permutation(len(self.dataset))
            for shard in order[stripe::count]:
                length = self.dataset.get_shard_length(int(shard))
                if skip >= length:
                    skip -= length
                    continue
                transform = self.dataset.processor.train_image_transform
                if isinstance(transform, TrainingRGB):
                    transform.rng = np.random.default_rng([self.seed, epoch, int(shard), 2])
                samples = self.dataset.get_shard(int(shard))
                if len(samples) != length:
                    raise ValueError("GR00T shard length changed during training")
                rng = np.random.default_rng([self.seed, epoch, int(shard), 1])
                for i in rng.permutation(length)[skip:]:
                    yield samples[i]
                del samples
                skip = 0
            epoch += 1


def learning_rate(step, cfg):
    """Rate after `step` optimizer updates, independent of the current round's max_steps."""
    peak, plateau = cfg["bc_lr"], cfg["awbc_lr"]
    boundary = cfg["initial_steps"]
    warmup, decay = cfg["warmup_steps"], cfg["decay_start_steps"]
    if step < warmup:
        return cfg["warmup_start_lr"] + (peak - cfg["warmup_start_lr"]) * step / warmup
    if step < boundary:
        progress = (step - warmup) / (boundary - warmup)
        return plateau + (peak - plateau) * (1 + math.cos(math.pi * progress)) / 2
    if step <= decay:
        return plateau
    if step >= cfg["total_steps"]:
        return cfg["min_lr"]
    progress = (step - decay) / (cfg["total_steps"] - decay)
    return cfg["min_lr"] + (plateau - cfg["min_lr"]) * (1 + math.cos(math.pi * progress)) / 2


def scheduler(optimizer, cfg):
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate(step, cfg) / cfg["bc_lr"])


def train(job):
    from gr00t.experiment import experiment
    from transformers import TrainerCallback

    start, target = job["start"], job["target"]
    cfg = job["settings"]
    # A fixed demo dataset has one continuous sample stream across all evaluations.
    recovery = cfg["enable_recovery"]
    stream_start = start if recovery else 0
    weighted = recovery and start > 0
    resume = job["resume"]
    current = job["step"]
    output = Path(job["output"])

    class CommitCheckpoint(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == target:
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):
            # This callback runs after GR00T has copied its processor and stats.
            folder = output / f"checkpoint-{state.global_step}"
            record = dict(fingerprint=job["fingerprint"], step=state.global_step,
                          batch_size=cfg["batch_size"],
                          consumed_batches=state.global_step - stream_start)
            pending = folder / "loop.tmp"
            pending.write_text(json.dumps(record))
            pending.replace(folder / "loop.json")

    class LoopTrainer(experiment.Gr00tTrainer):
        def train(self, resume_from_checkpoint=None, **kwargs):
            self.add_callback(CommitCheckpoint())
            return super().train(resume_from_checkpoint=resume, **kwargs)

        def create_scheduler(self, num_training_steps, optimizer=None):
            if self.lr_scheduler is None:
                self.lr_scheduler = scheduler(optimizer or self.optimizer, cfg)
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def get_train_dataloader(self):
            dataset, = self.train_dataset.datasets
            if bool(getattr(dataset, "advantage_weighted_sft", False)) != weighted:
                raise RuntimeError("GR00T dataset weighting does not match training phase")
            workers = min(cfg["loader_workers"], len(dataset))
            stream = FrameStream(dataset, cfg["seed"] + stream_start, cfg["batch_size"], current - stream_start)
            return DataLoader(
                stream, batch_size=cfg["batch_size"], num_workers=workers, pin_memory=True,
                collate_fn=self.data_collator, persistent_workers=workers > 0,
                multiprocessing_context=self.multiprocessing_context if workers else None,
            )

        def save_model(self, output_dir=None, **kwargs):
            # experiment.run also requests a duplicate final model in the run root.
            if output_dir is None and (output / f"checkpoint-{target}" / "loop.json").exists():
                return
            return super().save_model(output_dir, **kwargs)

    # Scope the subclass to this training subprocess. Keep upstream launch defaults,
    # model construction, loss, checkpoint format and optimizer restoration intact.
    experiment.Gr00tTrainer = LoopTrainer
    sys.argv = [
        "launch_finetune", "--base-model-path", resume or cfg["base_model"],
        "--dataset-path", job["dataset"], "--embodiment-tag", "UNITREE_G1_SONIC",
        "--shortest-image-edge", str(gemini336l.HEIGHT), "--crop-fraction", "1.0", "--random-rotation-angle", "0",
        "--output-dir", str(output), "--num-gpus", "1", "--global-batch-size", str(cfg["batch_size"]),
        "--gradient-accumulation-steps", "1", "--max-steps", str(target),
        "--learning-rate", str(cfg["bc_lr"]), "--warmup-ratio", "0", "--save-steps", str(cfg["save_steps"]),
        "--save-total-limit", "2", "--episode-sampling-rate", "1.0",
        "--dataloader-num-workers", str(cfg["loader_workers"]), "--num-shards-per-epoch", "338",
    ]
    if resume:
        sys.argv.append("--inherit-checkpoint-normalization")
    if weighted:
        sys.argv.append("--advantage-weighted-sft")
    launch()


if __name__ == "__main__":
    train(json.loads(Path(sys.argv[1]).read_text()))
