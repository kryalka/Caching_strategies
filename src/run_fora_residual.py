import sys
from pathlib import Path

import torch
import yaml

from src.calibration import calibrate_fora, calibrate_hidden
from src.data import load_drawbench
from src.evaluation import evaluate_drawbench, evaluate_schedule, save_result
from src.model import PixArtWrapper
from src.recache import build_variants
from src.strategies.fora_hidden import FORAHidden
from src.strategies.fora_residual import FORAResidual


def make_cache(model, config, saved, strength):
    """
    Выбирает вариант FORA и возвращает его вместе с названием эксперимента.
    При strength = 0 оставляет только основную поправку.
    """
    steps = config["compute_steps"]
    name = config["name"]

    if strength == 0:
        cache = FORAResidual(model, saved["weights"], steps)
    else:
        cache = FORAHidden(model, saved["weights"], steps, saved["heads"], strength)
        name += "_hidden_" + str(strength)

    return cache, name


def evaluate_fora(model, drawbench, config, cache, name):
    """
    Сравнивает расписания FORA на одних и тех же промптах.
    Веса корректоров во всех вариантах одинаковые.
    """
    evaluation = config["evaluation"]
    rows = [drawbench["rows"][i] for i in evaluation["prompt_indices"]]
    steps = config["compute_steps"]
    schedules = {"baseline": steps}
    schedules.update(build_variants(steps, evaluation))

    for label, schedule in schedules.items():
        mse = evaluate_schedule(model, drawbench, rows, schedule, cache)
        experiment = name if label == "baseline" else name + "_" + label
        save_result(experiment + "_holdout_" + str(len(rows)), mse)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    filename = sys.argv[1]
    with (root / "configs" / filename).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    mode = config["mode"]
    output_dir = root / "src" / "runs" / config["name"]
    weights_path = output_dir / "weights.pt"

    if mode in ("evaluate", "submission"):
        saved = torch.load(weights_path, map_location="cpu", weights_only=True)

    # загружаем PixArt с исходными параметрами
    drawbench = load_drawbench()
    model = PixArtWrapper(drawbench["model_id"], revision=drawbench["revision"],
                          device="cuda", num_steps=drawbench["num_steps"])
    model.pipe.set_progress_bar_config(disable=True)

    if mode == "calibrate":
        weights = calibrate_fora(model, drawbench, config)
        saved = {"weights": weights}

        if "hidden" in config:
            saved["heads"] = calibrate_hidden(model, drawbench, config, weights)

        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(saved, weights_path)

    elif mode == "evaluate":
        # сравниваем несколько значений на одних и тех же промптах
        for strength in config["evaluation"].get("strengths", [0]):
            cache, name = make_cache(model, config, saved, strength)
            evaluate_fora(model, drawbench, config, cache, name)

    elif mode == "submission":
        # для всех 200 промптов используем одно выбранное значение
        strength = config.get("strength", 0)
        cache, name = make_cache(model, config, saved, strength)
        name += "_full"

        evaluate_drawbench(
            drawbench["rows"],
            cache=cache,
            compute_steps=config["compute_steps"],
            output_path=output_dir / f"submission_{name}.csv",
            drawbench=drawbench,
            model=model,
            experiment=name
        )
