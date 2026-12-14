import json
from pathlib import Path

import torch
import yaml
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.model import PixArtWrapper
from src.recache import build_variants, train_policy
from src.strategies.fora import FORA
from src.data import load_drawbench
from src.evaluation import evaluate_schedule, save_result


def evaluate_manual(model, drawbench, manual):
    """
    Сравнивает заданные вручную расписания FORA на первых промптах DrawBench.
    """
    rows = drawbench["rows"][:manual["limit"]]
    fora = FORA(model)

    for name, steps in manual["schedules"].items():
        mse = evaluate_schedule(model, drawbench, rows, steps, fora)
        save_result(f"fora_{name}_{len(rows)}", mse)


def train_recache(model, drawbench, config, output_dir):
    """
    Обучает ReCache, сохраняет расписание и сравнивает его
    с исходным ручным вариантом.
    """

    rows = drawbench["rows"]
    training = config["training"]
    start, stop = config["train_range"]

    schedule, logits = train_policy(model, drawbench, rows[start:stop], training)
    print("Расписание:", schedule)

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "schedule.json").open("w", encoding="utf-8") as file:
        json.dump({"compute_steps": schedule, "logits": logits}, file, indent=4)

    fora = FORA(model)
    schedules = {
        "early": training["initial_compute_steps"],
        "recache": schedule
    }

    for start, stop in config["eval_ranges"]:
        for name, steps in schedules.items():
            mse = evaluate_schedule(model, drawbench, rows[start:stop], steps, fora)
            save_result(f"fora_{name}_{start}_{stop - 1}", mse)


def search_schedules(model, drawbench, experiments, schedule):
    """
    Проверяет, как меняется MSE, если добавить или заменить один шаг
    в расписании ReCache.
    """
    fora = FORA(model)

    for name, experiment in experiments.items():
        rows = [drawbench["rows"][i] for i in experiment["prompt_indices"]]
        variants = {"baseline": schedule}
        variants.update(build_variants(schedule, experiment))

        for label, steps in variants.items():
            mse = evaluate_schedule(model, drawbench, rows, steps, fora)
            save_result(f"recache_{name}_{label}", mse)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    runs = root / "src" / "runs"

    with (root / "configs" / "recache.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    drawbench = load_drawbench()
    model = PixArtWrapper(drawbench["model_id"], revision=drawbench["revision"],
                          device=device, num_steps=drawbench["num_steps"])
    model.pipe.set_progress_bar_config(disable=True)

    with sdpa_kernel(SDPBackend.MATH):
        if config["mode"] == "manual":
            evaluate_manual(model, drawbench, config["manual"])

        elif config["mode"] == "train":
            train_recache(model, drawbench, config, runs / "recache")

        elif config["mode"] == "search":
            with (runs / "recache" / "schedule.json").open(encoding="utf-8") as file:
                data = json.load(file)

            search_schedules(model, drawbench, config["experiments"], data["compute_steps"])
