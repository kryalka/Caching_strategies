import base64
import csv
import zlib
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from .data import make_inputs

HEADER = ("id", "pixels")


def write_image(writer, prompt_id, image):
    for strip_id, strip in enumerate(np.split(np.asarray(image), 64)):
        compressed = zlib.compress(strip.tobytes(), level=1)
        encoded = base64.b64encode(compressed).decode("ascii")
        writer.writerow((f"p{prompt_id:03d}-s{strip_id:02d}", encoded))


def evaluate_drawbench(dataset, drawbench, model, cache=None, compute_steps=None,
                       output_path="submission.csv", experiment=None):
    if compute_steps is not None:
        compute_steps = tuple(compute_steps)

    prompt_ids = {(prompt, seed): i for i, (prompt, seed, _) in enumerate(drawbench["rows"])}
    errors = []
    total_flops = 0
    path = Path(output_path)

    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)

        for row in tqdm(dataset):
            prompt, seed, _ = row
            prompt_id = prompt_ids[prompt, seed]
            reference, _ = drawbench["references"][seed]
            image, flops = model.generate(make_inputs(row, drawbench, model), cache=cache, compute_steps=compute_steps)

            diff = np.subtract(image, reference.numpy(), dtype=np.float32)
            errors.append(np.mean((diff / 255) ** 2))
            total_flops += flops
            write_image(writer, prompt_id, image)

    mean_tflops = total_flops / len(errors) / 1e12
    mse = np.mean(errors)
    if experiment is None:
        print("Mean pixel MSE:", mse)
    print("Mean denoising cost:", mean_tflops, "TFLOPs per image")

    if experiment is not None:
        save_result(experiment, mse)

    return path


def evaluate_schedule(model, drawbench, rows, steps, cache):
    """
    Генерирует картинки для выбранных промптов по заданному расписанию.
    Сравнивает их с эталонами и возвращает среднюю MSE.
    """
    total_mse = 0.0

    for row in tqdm(rows):
        inputs = make_inputs(row, drawbench, model)
        image, _ = model.generate(inputs, cache=cache, compute_steps=steps)
        reference, _ = drawbench["references"][row[1]]

        diff = np.subtract(image, reference.numpy(), dtype=np.float32)
        total_mse += float(np.mean((diff / 255) ** 2))

    return total_mse / len(rows)


def save_result(experiment, mse):
    """
    Записывает название эксперимента и MSE в results.csv.
    """
    path = Path(__file__).resolve().parent / "runs" / "results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(["experiment", "mse"])
        writer.writerow([experiment, mse])

    print(experiment, "MSE =", mse)
