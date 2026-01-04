# Copyright (c) Alibaba, Inc. and its affiliates.
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Literal

import numpy as np
import torch
from transformers.trainer_utils import EvalPrediction

from swift.utils import Serializer, get_logger
from swift.plugin.metric import METRIC_MAPPING

logger = get_logger()

'''
preds: nx1
labels: nx1
'''
def compute_f1(preds, labels):
    assert labels.ndim == preds.ndim == 1
    assert labels.shape[0] == preds.shape[0]
    TP = ((labels == 1) & (preds == 1)).sum(0)
    TN = ((labels == 0) & (preds == 0)).sum(0)
    FN = ((labels == 1) & (preds == 0)).sum(0)
    FP = ((labels == 0) & (preds == 1)).sum(0)
    recall = TP / (TP + FN) if TP + FN != 0 else torch.tensor(0)
    precision = TP / (TP + FP) if TP + FP != 0 else torch.tensor(0)
    f1score = 2 * precision * recall / (recall + precision) if TP != 0 else torch.tensor(0)
    return f1score

def compute_F1_metrics(eval_prediction: EvalPrediction) -> Dict[str, float]:
    output_metrics = []
    for k in range(eval_prediction.predictions.shape[-1]):
        metric = compute_f1(
            eval_prediction.predictions[:, k],
            eval_prediction.label_ids[:, k])
        output_metrics.append(metric)
    return {
        "f1_score": np.array(output_metrics).mean()
    }

def compute_F1_tl_e2e_metrics(eval_prediction: EvalPrediction) -> Dict[str, float]:
    output_metrics = []
    for k in range(eval_prediction.predictions.shape[-1]):
        metric = compute_f1(
            eval_prediction.predictions[:, k],
            eval_prediction.label_ids[:, k])
        output_metrics.append(metric)
    return {
        "forward_color": np.array(output_metrics[:5]).mean(),
        "forward_blink": np.array(output_metrics[5:7]).mean(),
        "forward_contdown": np.array(output_metrics[7:18]).mean(),
        "left_color": np.array(output_metrics[18:23]).mean(),
        "left_blink": np.array(output_metrics[23:25]).mean(),
        "left_contdown": np.array(output_metrics[25:36]).mean(),
    }


def preprocess_logits_for_F1(logits: torch.Tensor, labels: torch.Tensor, threshold=0.5) -> torch.Tensor:
    if isinstance(logits, (list, tuple)):
        logits = logits[0]
    logits = torch.nn.functional.sigmoid(logits)
    logits[logits > threshold] = 1
    logits[logits != 1] = 0
    return logits


# Add your own metric calculation method here, use --metric xxx to train
METRIC_MAPPING['F1'] = (compute_F1_metrics, preprocess_logits_for_F1)
METRIC_MAPPING['F1_tl_e2e'] = (compute_F1_tl_e2e_metrics, preprocess_logits_for_F1)
