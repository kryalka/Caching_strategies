from .base import BaseCachingHelper

UNIFORM_STEPS = [0, 3, 6, 9, 12, 15, 18, 21, 24]


class FORA(BaseCachingHelper):
    single_steps = ()

    def wrap_layer(self, layer):
        forward = layer.forward
        self.function_dict[layer] = forward

        def wrapped_forward(*args, **kwargs):
            # на одноветочном шаге считаем слой, сохраняя кеш обеих ветвей
            if self.timestep in self.single_steps:
                return forward(*args, **kwargs)
            if self.recalculate:
                self.cached_output[layer] = forward(*args, **kwargs)
            return self.cached_output[layer]

        layer.forward = wrapped_forward

    def wrap_model(self):
        self.wrap_transformer()
        for block in self.model.pipe.transformer.transformer_blocks:
            for layer in (block.attn1, block.attn2, block.ff):
                self.wrap_layer(layer)
