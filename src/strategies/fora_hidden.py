from contextlib import contextmanager

import torch
import torch.nn.functional as F

from .fora_residual import FORAResidual


def to_patches(sample):
    """
    Для каждого участка 2 на 2 собирает значения четырёх каналов
    в одну строку из 16 чисел.
    """
    return F.pixel_unshuffle(sample, 2)[0].flatten(1).T


class FORAHidden(FORAResidual):
    """
    Добавляет вторую поправку к шуму. Для неё использует выход последнего
    блока PixArt и изменение шума между полными пересчётами.
    """

    def __init__(self, model, weights, compute_steps, heads, strength):
        super().__init__(model, weights, compute_steps)
        self.strength = strength
        self.heads = {}
        for step in heads:
            matrix = heads[step]
            matrix = matrix.to(model.device)
            self.heads[step] = matrix.contiguous()

    def save_tokens(self, block, inputs, output):
        # на шагах с кешем продолжаем использовать последний полный шаг
        if self.recalculate:
            self.tokens = output.float()

    def remember_full_step(self, sample, prediction):
        # на шаге 0 предыдущего полного пересчёта ещё нет
        if self.anchor is None:
            difference = torch.zeros_like(prediction, dtype=torch.float32)
        else:
            previous_noise = self.anchor[1]
            difference = prediction.float() - previous_noise.float()
        self.history = to_patches(difference)
        super().remember_full_step(sample, prediction)

    @contextmanager
    def inference(self, compute_steps=None):
        block = self.model.pipe.transformer.transformer_blocks[-1]
        with super().inference(compute_steps), block.register_forward_hook(self.save_tokens):
            try:
                yield
            finally:
                self.tokens = None
                self.history = None

    def features(self):
        # для каждого патча берём обе ветви CFG и изменение шума
        return torch.cat([self.tokens[0], self.tokens[1], self.history], dim=1)

    def correct_prediction(self, step, prediction, sample, anchor):
        # сначала применяем обычный корректор FORA
        corrected = super().correct_prediction(step, prediction, sample, anchor)
        if step not in self.heads:
            return corrected

        # в матрице подряд лежат веса обеих ветвей CFG, истории и смещение
        matrix = self.heads[step]
        width = self.tokens.shape[-1]
        token_weights = matrix[:2 * width].reshape(2, width, -1)

        patches = torch.bmm(self.tokens, token_weights).sum(dim=0) + matrix[-1]
        patches = patches + self.history @ matrix[2 * width:-1]

        # возвращаем патчи в форму предсказания шума
        height, width = sample.shape[-2:]
        grid = patches.T.reshape(1, -1, height // 2, width // 2)
        delta = F.pixel_shuffle(grid, 2)
        return (corrected.float() + self.strength * delta).to(corrected.dtype)
