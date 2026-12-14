from pathlib import Path

import torch
import yaml

from src.calibration import calibrate_l2p
from src.data import load_drawbench
from src.evaluation import evaluate_drawbench, evaluate_schedule, save_result
from src.model import PixArtWrapper
from src.strategies.l2p import L2P


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    with (root / "configs" / "l2p.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    mode = config["mode"]
    name = config["name"]
    output_dir = root / "src" / "runs" / name
    weights_path = output_dir / "weights.pt"

    drawbench = load_drawbench()
    model = PixArtWrapper(drawbench["model_id"], revision=drawbench["revision"],
                          device="cuda", num_steps=drawbench["num_steps"])
    model.pipe.set_progress_bar_config(disable=True)

    if mode == "calibrate":
        W = calibrate_l2p(model, drawbench, config)
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"W": W, "compute_steps": config["compute_steps"]}, weights_path)

    elif mode in ("evaluate", "submission"):
        # столбцы W - это буквально полные шагам именно этого расписания
        saved = torch.load(weights_path, map_location="cpu", weights_only=True)
        steps = saved["compute_steps"]
        cache = L2P(model, saved["W"])

        if mode == "evaluate":
            evaluation = config["evaluation"]
            group = evaluation["group"]
            rows = [drawbench["rows"][i] for i in evaluation[group]]
            mse = evaluate_schedule(model, drawbench, rows, steps, cache)
            save_result(name + "_" + group + "_" + str(len(rows)), mse)

        else:
            name += "_full"
            evaluate_drawbench(
                drawbench["rows"],
                cache=cache,
                compute_steps=steps,
                output_path=output_dir / f"submission_{name}.csv",
                drawbench=drawbench,
                model=model,
                experiment=name
            )
