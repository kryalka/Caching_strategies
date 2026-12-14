from contextlib import contextmanager
from functools import wraps

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .fora import FORA


def residual_features(prediction, sample, anchor):
    """
    Собирает текущий латент, предсказание шума и их изменения
    с последнего полного пересчёта.
    """
    last_sample, last_prediction = anchor
    sample = sample.float()
    prediction = prediction.float()

    return torch.cat([
        sample, prediction,
        sample - last_sample.float(),
        prediction - last_prediction.float()], dim=1)


class FORAResidual(FORA):
    """
    Исправляет предсказание шума на шагах, где FORA использует кеш.
    Для каждого выбранного шага есть свой корректор.
    """

    def __init__(self, model, weights, compute_steps=None):
        super().__init__(model)
        self.default_compute_steps = compute_steps
        self.weights = {}
        self.anchor = None

        # для каждого шага храним своё ядро свёртки и смещение
        for step in weights:
            kernel, bias = weights[step]
            kernel = kernel.float().to(model.device)
            bias = bias.float().to(model.device)
            self.weights[step] = (kernel, bias)

    def remember_full_step(self, sample, prediction):
        self.anchor = (sample, prediction)

    def correct_prediction(self, step, prediction, sample, anchor):
        if step not in self.weights:
            return prediction

        features = residual_features(prediction, sample, anchor)
        kernel, bias = self.weights[step]
        correction = F.conv2d(features, kernel, bias, padding="same")
        return (prediction.float() + correction).to(prediction.dtype)

    @contextmanager
    def inference(self, compute_steps=None):
        if compute_steps is None:
            compute_steps = self.default_compute_steps

        scheduler = self.model.pipe.scheduler
        original_step = scheduler.step

        @wraps(original_step)
        def corrected_step(model_output, timestep, sample, *args, **kwargs):
            # после вызова трансформера счётчик FORA уже увеличился на один
            step = self.timestep - 1

            # на этих шагах уже применили поправку CFG
            if step in self.single_steps:
                return original_step(model_output, timestep, sample, *args, **kwargs)

            if step in self.compute_steps:
                self.remember_full_step(sample, model_output)
            else:
                model_output = self.correct_prediction(step, model_output, sample, self.anchor)

            return original_step(model_output, timestep, sample, *args, **kwargs)

        with sdpa_kernel(SDPBackend.MATH), super().inference(compute_steps):
            scheduler.step = corrected_step
            try:
                yield
            finally:
                scheduler.step = original_step
                self.anchor = None
