"""Callbacks for opt-in single-GPU VLM memory offloading and clean mid-horizon checkpoint pauses."""

from __future__ import annotations

import logging

from transformers import TrainerCallback

from halo.model_loading.vlm_memory import offload_frozen_aux_modules
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


class AuxModuleOffloadCallback(TrainerCallback):
    """Offload frozen auxiliary tables to CPU once Trainer init (PEFT wrapping + ``model.to(device)``) finishes."""

    def __init__(self, model=None):
        self._model = model

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        target = model if model is not None else self._model
        if target is not None:
            offload_frozen_aux_modules(target)
        return control


class StopAfterStepsCallback(TrainerCallback):
    """Stop training cleanly after ``stop_after_steps`` optimizer steps without altering the LR schedule horizon."""

    def __init__(self, stop_after_steps: int):
        if stop_after_steps < 1:
            raise ValueError(f"stop_after_steps must be >= 1, got {stop_after_steps}.")
        self.stop_after_steps = int(stop_after_steps)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.stop_after_steps:
            control.should_log = True
            control.should_evaluate = getattr(args, "eval_strategy", "no") != "no"
            control.should_save = True
            control.should_training_stop = True
            if is_global_main_process():
                logger.info(
                    f"StopAfterStepsCallback: reached step {state.global_step} >= {self.stop_after_steps}; "
                    f"saving full checkpoint and stopping cleanly (LR schedule horizon unchanged)."
                )
        return control
