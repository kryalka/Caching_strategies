import matplotlib.pyplot as plt

from .data import make_inputs
from .strategies.fora import UNIFORM_STEPS


def preview_fora(drawbench, model, fora):
    row = drawbench["rows"][0]
    inputs = make_inputs(row, drawbench, model)

    saved_image, saved_flops = drawbench["references"][row[1]]
    full_image, full_flops = model.generate(inputs)
    fora_image, fora_flops = model.generate(inputs, cache=fora, compute_steps=UNIFORM_STEPS)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle(f"Prompt: '{row[0]}'", y=-0.05, va="bottom")
    for ax, image, name, flops in zip(
        axes,
        (saved_image.numpy(), full_image, fora_image),
        ("Saved teacher", "Full inference", "FORA"),
        (saved_flops, full_flops, fora_flops),
    ):
        ax.imshow(image)
        ax.set_title(f"{name}, {flops / 1e12:.2f} TFLOPs")
        ax.axis("off")
    plt.tight_layout()
    plt.show()
