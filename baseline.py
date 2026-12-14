from pathlib import Path

import torch

from src.data import load_drawbench
from src.evaluation import evaluate_drawbench
from src.model import PixArtWrapper
from src.preview import preview_fora
from src.strategies.fora import FORA, UNIFORM_STEPS


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    drawbench = load_drawbench()

    prompt, seed, (embeds, mask) = drawbench["rows"][0]

    print("Prompt:", prompt)
    print("Noise seed:", seed)
    print("prompt_embeds.shape =", tuple(embeds.shape))
    print("prompt_attention_mask.shape =", tuple(mask.shape))

    model = PixArtWrapper(drawbench["model_id"], revision=drawbench["revision"], device=device, num_steps=drawbench["num_steps"])

    fora = FORA(model)
    preview_fora(drawbench, model, fora)

    evaluate_drawbench(
        drawbench["rows"],
        cache=fora,
        compute_steps=UNIFORM_STEPS,
        output_path=Path(__file__).resolve().parent / "fora_uniform.csv",
        drawbench=drawbench,
        model=model,
    )
