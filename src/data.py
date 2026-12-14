from pathlib import Path

import torch


def load_drawbench(teacher_path=None):
    if teacher_path is None:
        root = Path(__file__).resolve().parents[1]
        teacher_path = root / "teacher.pt"
        if not teacher_path.is_file() and (root.parent / "teacher.pt").is_file():
            teacher_path = root.parent / "teacher.pt"
    teacher_path = Path(teacher_path)
    if not teacher_path.is_file():
        url = "https://drive.usercontent.google.com/download?id=1dMl_SAyXnh3BkF_LixsfIPuxAoBeN-iB&export=download&confirm=t"
        torch.hub.download_url_to_file(url, str(teacher_path))

    return torch.load(teacher_path, map_location="cpu", weights_only=True)


def make_inputs(row, drawbench, model):
    _, seed, (embeds, mask) = row
    empty, empty_mask = drawbench["empty"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    return dict(
        prompt_embeds=embeds, prompt_attention_mask=mask,
        negative_prompt_embeds=empty, negative_prompt_attention_mask=empty_mask,
        latents=torch.randn(model.latent_shape, generator=rng, dtype=embeds.dtype, device="cpu"),
    )
