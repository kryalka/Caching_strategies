import sys
from pathlib import Path

import torch
import yaml

from src.calibration import calibrate_cfg
from src.data import load_drawbench
from src.evaluation import evaluate_drawbench, evaluate_schedule, save_result
from src.model import PixArtWrapper
from src.strategies.hybrid import Hybrid
from src.strategies.l2p import L2P


root = Path(__file__).resolve().parents[1]
runs = root / "src" / "runs"


def load_config(filename):
    with (root / "configs" / filename).open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_weights(name):
    return torch.load(runs / name / "weights.pt", map_location="cpu", weights_only=True)


if __name__ == "__main__":
    filename = sys.argv[1] if len(sys.argv) > 1 else "hybrid.yaml"
    config = load_config(filename)
    mode = config["mode"]
    phase = config["phase"]
    switch_step = config["switch_step"]

    # берём то же расписание, на котором обучали L2P
    l2p_config = load_config("l2p.yaml")
    l2p = load_weights(l2p_config["name"])
    steps = l2p["compute_steps"]

    if mode != "diagnostic":
        fora_config = load_config("fora_improved.yaml")
        fora = load_weights(fora_config["name"])
        name = "fora_prefix_l2p_suffix" if phase == "prefix" else "l2p_prefix_fora_suffix"

    # при калибровке до нужного шага идём с обычным гибридом
    cfg_weights = {}
    if "single_steps" in config and mode in ("evaluate", "submission"):
        name = config["name"]
        saved = load_weights(name)
        for step in config["single_steps"]:
            cfg_weights[step] = saved[step]
            name += "_s" + str(step)

    drawbench = load_drawbench()
    model = PixArtWrapper(drawbench["model_id"], revision=drawbench["revision"],
                          device="cuda", num_steps=drawbench["num_steps"])
    model.pipe.set_progress_bar_config(disable=True)

    if mode == "diagnostic":
        # до переключения считаем всё полностью, дальше используем обычный L2P
        cache = L2P(model, l2p["W"], exact_prefix=switch_step)
        name = "l2p_exact_prefix_" + str(switch_step)
    else:
        cache = Hybrid(
            model=model,
            weights=fora["weights"],
            compute_steps=steps,
            heads=fora["heads"],
            strength=fora_config["strength"],
            W=l2p["W"],
            switch_step=switch_step,
            phase=phase,
            cfg_weights=cfg_weights
        )

    if mode == "calibrate":
        indices = l2p_config["calibration"]["prompt_indices"]
        weights = calibrate_cfg(model, drawbench, cache, indices, config["calibration"]["ridge"])
        output_dir = runs / config["name"]
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(weights, output_dir / "weights.pt")

    elif mode in ("evaluate", "diagnostic"):
        group = config["group"]
        indices = l2p_config["evaluation"][group]
        rows = [drawbench["rows"][i] for i in indices]
        mse = evaluate_schedule(model, drawbench, rows, steps, cache)
        save_result(name + "_" + group + str(len(rows)), mse)

    elif mode == "submission":
        output_dir = runs / name
        output_dir.mkdir(parents=True, exist_ok=True)
        evaluate_drawbench(
            drawbench["rows"],
            cache=cache,
            compute_steps=steps,
            output_path=output_dir / f"submission_{name}_full.csv",
            drawbench=drawbench,
            model=model,
            experiment=name + "_full"
        )
