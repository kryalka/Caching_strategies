from contextlib import contextmanager

import torch
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from torch.nn.attention import SDPBackend, sdpa_kernel

from .base import BaseCachingHelper


def predict_l2p(W, t, history, return_dict):
    """
    Умножает каждый сохранённый выход PixArt на его вес из W[t]
    и складывает результаты.
    """
    # каждая строка X_t — один сохранённый выход PixArt до CFG
    X_t = torch.stack(history).flatten(1).float()
    W_t = W[t, :len(history)]
    F_hat_t = W_t @ X_t

    # возвращаем результат в том же формате, что и PixArt
    F_hat_t = F_hat_t.reshape_as(history[-1]).to(history[-1].dtype)
    if return_dict:
        return Transformer2DModelOutput(sample=F_hat_t)
    return (F_hat_t,)


class L2P(BaseCachingHelper):
    """
    Предсказывает выход PixArt на пропущенных шагах по прошлым пересчётам.
    Например, если до шага 4 полностью пересчитаны шаги 0, 2 и 3,
    то их веса лежат в W[4, :3] в том же порядке.
    """

    def __init__(self, model, W, full_outputs=None, exact_prefix=0):
        super().__init__(model)
        self.W = W.to(model.device)
        self.full_outputs = full_outputs
        self.exact_prefix = exact_prefix

    @contextmanager
    def inference(self, compute_steps=None):
        with sdpa_kernel(SDPBackend.MATH), super().inference(compute_steps):
            yield

    def wrap_model(self):
        transformer = self.model.pipe.transformer
        forward = transformer.forward
        self.function_dict[transformer] = forward

        # при калибровке повторно используем полные выходы того же промпта
        full_outputs = {} if self.full_outputs is None else self.full_outputs
        history = []

        # мне было удобнее это вынести в отдельную функцию :\
        # тк юзаю в разных экспах
        def wrapped_forward(*args, **kwargs):
            t = self.timestep

            if t in self.compute_steps:
                if t not in full_outputs:
                    full_outputs[t] = forward(*args, **kwargs)
                output = full_outputs[t]
                history.append(output[0])
            elif t < self.exact_prefix:
                # в диагностике считаем шаг полностью, но не добавляем его в историю
                output = forward(*args, **kwargs)
            else:
                output = predict_l2p(self.W, t, history, kwargs.get("return_dict", True))

            self.timestep += 1
            return output

        transformer.forward = wrapped_forward
