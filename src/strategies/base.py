from contextlib import contextmanager
from operator import index


class BaseCachingHelper:
    def __init__(self, model):
        self.model = model
        self.function_dict = {}
        self.set_default()

    def set_default(self):
        self.timestep = 0
        self.recalculate = True
        self.compute_steps = set()
        self.cached_output = {}

    @contextmanager
    def inference(self, compute_steps=None):
        num_steps = self.model.num_steps
        steps = range(num_steps) if compute_steps is None else compute_steps
        self.compute_steps = set(map(index, steps))
        try:
            self.wrap_model()
            yield
        finally:
            for module, forward in self.function_dict.items():
                module.forward = forward
            self.function_dict.clear()
            self.set_default()

    def wrap_transformer(self):
        transformer = self.model.pipe.transformer
        forward = transformer.forward
        self.function_dict[transformer] = forward

        def wrapped_forward(*args, **kwargs):
            self.recalculate = self.timestep in self.compute_steps
            output = forward(*args, **kwargs)
            self.timestep += 1
            return output

        transformer.forward = wrapped_forward

    def wrap_model(self):
        raise NotImplementedError
