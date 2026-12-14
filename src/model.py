from contextlib import nullcontext

import torch
from diffusers import PixArtAlphaPipeline
from torch.utils.flop_counter import FlopCounterMode


class PixArtWrapper:
    def __init__(self, model_id, num_steps, revision=None, device="cuda"):
        self.pipe = PixArtAlphaPipeline.from_pretrained(
            model_id, revision=revision, text_encoder=None, tokenizer=None, dtype=torch.float16,
        ).to(device)
        size = self.pipe.transformer.config.sample_size
        self.latent_shape = (1, self.pipe.transformer.config.in_channels, size, size)
        self.device = device
        self.num_steps = num_steps

    @torch.inference_mode()
    def generate(self, inputs, cache=None, compute_steps=None):
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        scope = nullcontext() if cache is None else cache.inference(compute_steps)
        with FlopCounterMode(display=False) as counter:
            with scope:
                latent = self.pipe(
                    **inputs, negative_prompt=None, num_inference_steps=self.num_steps, output_type="latent",
                ).images
        pixels = self.pipe.vae.decode(latent / self.pipe.vae.config.scaling_factor).sample
        return self.pipe.image_processor.postprocess(pixels)[0], counter.get_total_flops()
