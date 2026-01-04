# Copyright (c) Alibaba, Inc. and its affiliates.
import numpy as np
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments
from transformers.loss.loss_utils import fixed_cross_entropy
from swift.plugin import extra_callbacks
from swift.utils import get_logger
import types
import torch
from torch.nn import BCEWithLogitsLoss,MSELoss
from typing import Callable, List, Optional, Tuple, Union
from transformers.models.qwen2.modeling_qwen2 import add_start_docstrings_to_model_forward,QWEN2_INPUTS_DOCSTRING
from transformers.cache_utils import Cache
from transformers.modeling_outputs import SequenceClassifierOutputWithPast
logger = get_logger()

'''
on_init_end 展示了如何修改模型loss计算方法
'''
class CustomCallback(TrainerCallback):
    """An early stop implementation"""

    def __init__(self):
        pass

    def on_init_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called at the end of the initialization of the [`Trainer`].
        """
        pass
        # def CustomForSequenceClassificationLoss(labels, pooled_logits, config, **kwargs):
        #     num_labels = config.num_labels
        #     if config.problem_type is None:
        #         if num_labels == 1:
        #             config.problem_type = "regression"
        #         elif num_labels > 1 and (labels.dtype == torch.long or labels.dtype == torch.int):
        #             config.problem_type = "single_label_classification"
        #         else:
        #             config.problem_type = "multi_label_classification"
        #
        #     labels = labels.to(pooled_logits.device)
        #     if config.problem_type == "regression":
        #         loss_fct = MSELoss()
        #         if num_labels == 1:
        #             loss = loss_fct(pooled_logits.squeeze(), labels.squeeze())
        #         else:
        #             loss = loss_fct(pooled_logits, labels)
        #     elif config.problem_type == "single_label_classification":
        #         loss = fixed_cross_entropy(pooled_logits.view(-1, num_labels), labels.view(-1), **kwargs)
        #     elif config.problem_type == "multi_label_classification":
        #         loss_fct = BCEWithLogitsLoss()
        #         polled_logits_forward_color=pooled_logits[...,:5]
        #         polled_logits_forward_blink=pooled_logits[...,5:7]
        #         polled_logits_forward_countdown=pooled_logits[...,7:18]
        #         polled_logits_left_color = pooled_logits[..., 18:23]
        #         polled_logits_left_blink = pooled_logits[..., 23:25]
        #         polled_logits_left_countdown = pooled_logits[..., 25:36]
        #
        #         labels_forward_color = labels[..., :5]
        #         labels_forward_blink = labels[..., 5:7]
        #         labels_forward_countdown = labels[..., 7:18]
        #         labels_left_color = labels[..., 18:23]
        #         labels_left_blink = labels[..., 23:25]
        #         labels_left_countdown = labels[..., 25:36]
        #         loss = loss_fct(polled_logits_forward_color, labels_forward_color)+\
        #                loss_fct(polled_logits_forward_blink, labels_forward_blink)+\
        #                loss_fct(polled_logits_forward_countdown, labels_forward_countdown)+\
        #                loss_fct(polled_logits_left_color, labels_left_color)+\
        #                loss_fct(polled_logits_left_blink, labels_left_blink)+\
        #                loss_fct(polled_logits_left_countdown, labels_left_countdown)
        #     return loss
        # kwargs["model"].model._loss_function = CustomForSequenceClassificationLoss

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called at the beginning of training.
        """
        pass

    def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called at the end of training.
        """
        pass

    def on_epoch_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called at the beginning of an epoch.
        """
        pass

    def on_epoch_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called at the end of an epoch.
        """
        pass

    def on_step_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called at the beginning of a training step. If using gradient accumulation, one training step might take
        several inputs.
        """
        pass

    def on_pre_optimizer_step(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called before the optimizer step but after gradient clipping. Useful for monitoring gradients.
        """
        pass

    def on_optimizer_step(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called after the optimizer step but before gradients are zeroed out. Useful for monitoring gradients.
        """
        pass

    def on_substep_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called at the end of an substep during gradient accumulation.
        """
        pass

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called at the end of a training step. If using gradient accumulation, one training step might take
        several inputs.
        """
        pass

    def on_evaluate(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called after an evaluation phase.
        """
        pass

    def on_predict(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, metrics, **kwargs):
        """
        Event called after a successful prediction.
        """
        pass

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called after a checkpoint save.
        """
        pass

    def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called after logging the last logs.
        """
        pass

    def on_prediction_step(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called after a prediction step.
        """
        pass


# extra_callbacks = []
# This example shows a simple example of EarlyStop Callback, uncomment this to use
extra_callbacks.append(CustomCallback())
