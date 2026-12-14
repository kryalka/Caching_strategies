from .fora_hidden import FORAHidden
from .l2p import predict_l2p
from .single_cfg import conditional_inputs, predict_cfg


class Hybrid(FORAHidden):
    """
    Сочетает FORA и L²P. При phase="prefix" до шага switch_step
    использует FORA, а после него — L²P. Иначе порядок обратный.
    """

    def __init__(self, model, weights, compute_steps, heads, strength, W, switch_step, phase,
                 cfg_weights=None):
        super().__init__(model, weights, compute_steps, heads, strength)
        self.W = W.to(model.device)
        self.switch_step = switch_step
        self.phase = phase
        self.cfg_weights = {}
        if cfg_weights:
            for step, matrix in cfg_weights.items():
                self.cfg_weights[step] = matrix.to(model.device)
        self.single_steps = self.cfg_weights.keys()

    def set_default(self):
        super().set_default()
        self.cfg_anchor = None

    def use_fora(self, t):
        if self.phase == "prefix":
            return t < self.switch_step
        return t > self.switch_step

    def wrap_transformer(self):
        transformer = self.model.pipe.transformer
        forward = transformer.forward
        self.function_dict[transformer] = forward
        history = []

        def wrapped_forward(hidden_states, **kwargs):
            t = self.timestep
            self.recalculate = t in self.compute_steps and t not in self.single_steps
            return_dict = kwargs.get("return_dict", True)

            if t in self.single_steps:
                sample = hidden_states[1:]
                cond = forward(sample, **conditional_inputs(kwargs))[0]
                output = predict_cfg(sample, cond, self.cfg_anchor, self.cfg_weights[t], return_dict)
            elif self.recalculate:
                output = forward(hidden_states, **kwargs)
                previous = history[-1] if history else None
                self.cfg_anchor = (hidden_states[1:], output[0], previous)
            elif self.use_fora(t):
                # слои внимания и FFN используют кеш FORA
                output = forward(hidden_states, **kwargs)
            else:
                output = predict_l2p(self.W, t, history, return_dict)

            # шаг 16 входит в исходное расписание L2P, а дополнительный шаг 7 — нет
            if t in self.compute_steps:
                history.append(output[0])
            self.timestep += 1
            return output

        transformer.forward = wrapped_forward

    def correct_prediction(self, step, prediction, sample, anchor):
        # поправки FORA применяем только на её шагах
        if self.use_fora(step):
            return super().correct_prediction(step, prediction, sample, anchor)
        return prediction
