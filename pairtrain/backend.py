"""Single-device Eole training with restart state saved alongside each optimizer."""

import math
import random
from pathlib import Path

import torch
from eole.constants import CorpusTask
from eole.inputters.dynamic_iterator import build_dynamic_dataset_iter
from eole.models.model_saver import TrainingModelSaver
from eole.training.launcher import validate_training
from eole.training.worker import _run_training, configure_process, prepare_trainer
from eole.utils.logging import init_logger

from .batching import training_batches
from .checkpoints import PAYLOAD, BestCheckpoint, read, save, steps


class CheckpointSaver(TrainingModelSaver):
    """Eole 0.7.4 stages the entire step, then publishes and rotates it atomically."""

    def __init__(self, context, trainer, device_id, plan, dataset):
        config = context.config
        running = config.training
        super().__init__(
            running.model_path,
            trainer.model,
            config,
            context.vocabs,
            trainer.optim,
            running.keep_checkpoint,
            running.save_format,
            device_id,
            context.transforms,
        )
        self.fingerprint = plan["fingerprint"]
        self.dataset = dataset
        self.stopper = trainer.earlystopper
        self.event = None
        directory = Path(self.model_path)
        self.best = BestCheckpoint(directory) if self.stopper else None
        # The default queue starts empty, including when train_from is set.
        retained = steps(directory)
        self.checkpoint_queue.extend(p.name for p in retained.values())
        if self.best and retained:
            pinned = directory / "best"
            if pinned.is_dir():
                retained[read(pinned / "progress.json")["step"]] = pinned
            for step, folder in retained.items():
                score = read(folder / "progress.json")["validation_perplexity"]
                if score is not None and score < self.best.perplexity:
                    self.best.step, self.best.perplexity = step, score
                    self.best.saved = step if folder == pinned else None

    def progress(self, event):
        score = event.validation_perplexity
        if score is not None and (not math.isfinite(score) or score <= 0):
            raise ValueError(f"Invalid validation perplexity at step {event.step}.")
        self.event = event
        if self.best:
            self.best(event)

    def _save_optimizer(self):
        super()._save_optimizer()
        directory = Path(self.step_dir)
        state = {
            "torch": torch.get_rng_state(),
            "python": random.getstate(),
            "data": self.dataset.mixer.cursor,
        }
        if self.device_id >= 0:
            state["cuda"] = torch.cuda.get_rng_state(self.device_id)
        if self.optim.amp:
            state["scaler"] = self.optim._scaler.state_dict()
        if self.stopper:
            state["patience"] = {
                "best_step": self.stopper.current_step_best,
                "best_score": self.stopper.early_stopping_scorers[0].best_score,
                "current": self.stopper.current_tolerance,
                "stalled": self.stopper.stalled_tolerance,
            }
        torch.save(state, directory / "state.pt")

    def _save_config(self):
        # Eole writes config last, while the step is still in its staging directory.
        super()._save_config()
        directory = Path(self.step_dir)
        sizes = {name: (directory / name).stat().st_size for name in PAYLOAD}
        save(
            directory / "progress.json",
            {
                "step": self.event.step,
                "learning_rate": self.event.learning_rate,
                "validation_perplexity": self.event.validation_perplexity,
                "stopped_early": bool(self.stopper and self.stopper.has_stopped()),
                "fingerprint": self.fingerprint,
                "sizes": sizes,
            },
        )

    def restore(self, folder):
        state = torch.load(folder / "state.pt", weights_only=True, map_location="cpu")
        torch.set_rng_state(state["torch"])
        random.setstate(state["python"])
        if self.device_id >= 0 and "cuda" in state:
            torch.cuda.set_rng_state(state["cuda"], self.device_id)
        if self.optim.amp:
            self.optim._scaler.load_state_dict(state["scaler"])
        if self.stopper:
            saved = state["patience"]
            self.stopper.current_step_best = saved["best_step"]
            self.stopper.early_stopping_scorers[0].best_score = saved["best_score"]
            if saved["current"] and saved["stalled"]:
                self.stopper.current_tolerance = saved["current"]
                self.stopper.stalled_tolerance = saved["stalled"]
        return state["data"]


def train(config, plan):
    """Use the same Eole worker as the CUDA trial and retain its native optimizer recovery."""
    validate_training(config)
    init_logger(config.log_file)
    device_id = 0 if config.training.gpu_ranks else -1
    configure_process(config, device_id)
    context, trainer = prepare_trainer(config, device_id)
    try:
        running = context.config.training
        train_iter = build_dynamic_dataset_iter(
            context.config, context.transforms, context.vocabs, device_id=device_id
        )
        saver = trainer.model_saver = CheckpointSaver(
            context, trainer, device_id, plan, train_iter
        )
        valid_iter = build_dynamic_dataset_iter(
            context.config,
            context.transforms,
            context.vocabs,
            task=CorpusTask.VALID,
            device_id=device_id,
        )
        cursor = None
        if running.train_from:
            completed = plan["resume"]["step"]
            optim = context.metadata["optim"]
            if (
                trainer.optim.training_step != completed + 1
                or optim.get("decay_step") != completed + 1
                or "optimizer" not in optim
            ):
                raise ValueError(
                    f"Optimizer state does not match checkpoint step {completed}."
                )
            cursor = saver.restore(Path(running.train_from))
        batches = training_batches(train_iter, cursor)
        validation = running.valid_steps
        if valid_iter is not None and running.train_steps % validation:
            # Eole saves the final update even between scheduled checks.
            validation = {
                *range(validation, running.train_steps, validation),
                running.train_steps,
            }
    except BaseException:
        trainer.report_manager.close()
        raise
    return _run_training(
        context.config,
        trainer,
        batches,
        valid_iter,
        validation,
        running.save_checkpoint_steps,
        on_progress=saver.progress,
    )
