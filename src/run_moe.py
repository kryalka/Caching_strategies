import sys

import torch

from src.calibration import calibrate_cfg, calibrate_fora, calibrate_hidden, calibrate_l2p
from src.data import load_drawbench
from src.evaluation import evaluate_drawbench
from src.model import PixArtWrapper
from src.run_hybrid import load_config, load_weights, runs
from src.strategies.hybrid import Hybrid
from src.strategies.moe import MoE, fit_router


def calibrate_expert(model, drawbench, base, indices):
    """
    Для одной группы промптов подбирает веса L²P и обучает корректоры FORA и CFG.
    """
    fora = load_config(base + "/fora_improved.yaml")
    l2p = load_config(base + "/l2p.yaml")
    cfg = load_config(base + "/single_cfg.yaml")

    # вместо всех 200 промптов берём только свою группу
    fora["calibration"]["prompt_indices"] = indices
    l2p["calibration"]["prompt_indices"] = indices

    W = calibrate_l2p(model, drawbench, l2p)
    weights = calibrate_fora(model, drawbench, fora)
    heads = calibrate_hidden(model, drawbench, fora, weights)

    # сохраняем всё, что понадобится для создания Hybrid
    expert = {
        "weights": weights,
        "heads": heads,
        "strength": fora["strength"],
        "compute_steps": l2p["compute_steps"],
        "W": W,
        "switch_step": cfg["switch_step"],
        "phase": cfg["phase"]
    }

    # передаём поля словаря expert как параметры обычного гибрида
    hybrid = Hybrid(model, **expert)

    # обучаем поправки CFG на этом гибриде и добавляем их в набор весов эксперта
    cfg_weights = calibrate_cfg(model, drawbench, hybrid, indices, cfg["calibration"]["ridge"])
    expert["cfg_weights"] = {step: cfg_weights[step] for step in cfg["single_steps"]}
    return expert


def calibrate_moe(model, drawbench, config, num_experts):
    """
    Группирует похожие промпты и для каждой группы обучает своего эксперта.
    Возвращает роутер и веса всех экспертов.
    """
    router, groups = fit_router(drawbench["rows"], num_experts, config["router_seed"])
    experts = []
    for i, indices in enumerate(groups):
        print("Эксперт", i + 1, "из", num_experts)
        expert = calibrate_expert(model, drawbench, config["base"], indices)
        experts.append(expert)

    return {"router": router, "experts": experts}


def make_submission(model, drawbench, name):
    """
    Загружает роутер и экспертов, генерирует картинки в порядке DrawBench
    и записывает их в CSV для Kaggle.
    """
    saved = load_weights(name)
    experts = [Hybrid(model, **expert) for expert in saved["experts"]]
    moe = MoE(model, saved["router"], experts)

    evaluate_drawbench(
        drawbench["rows"],
        drawbench=drawbench,
        model=moe,
        output_path=runs / name / f"submission_{name}_full.csv",
        experiment=name + "_full"
    )


if __name__ == "__main__":
    config = load_config("moe.yaml")
    mode = sys.argv[1] if len(sys.argv) > 1 else config["mode"]

    drawbench = load_drawbench()
    model = PixArtWrapper(drawbench["model_id"], revision=drawbench["revision"], device="cuda", num_steps=drawbench["num_steps"])
    model.pipe.set_progress_bar_config(disable=True)

    for num_experts in config["expert_counts"]:
        name = config["name"] + str(num_experts)
        if mode == "calibrate":
            saved = calibrate_moe(model, drawbench, config, num_experts)
            output_dir = runs / name
            output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(saved, output_dir / "weights.pt")

        elif mode == "submission":
            make_submission(model, drawbench, name)
