import numpy as np
import torch
from tqdm.auto import tqdm

from src.data import make_inputs
from src.strategies.fora import FORA

def compute_schedule(ordered_indices):
    """
    Переводит индексы логитов в номера шагов, сортирует их и добавляет шаг 0.
    Например, из индексов [5, 1] получается расписание [0, 2, 6].
    """
    ind = ordered_indices.tolist()

    # прибавляем единицу, так как шаг ноль выполняется полностью
    step = [i + 1 for i in ind]
    # сортим в порядке выполнения диффузии
    step = sorted(step)
    steps = [0] + step

    return steps


def sample_schedules(logits, budget, samples, generator):
    """
    С помощью Gumbel-Top-k выбирает шаги для нескольких расписаний.
    Например, при budget = 9 нужно выбрать 8 шагов, потому что шаг 0 уже есть.
    Возвращает расписания и логарифмы вероятностей выбора шагов до сортировки.
    """

    # генерируем шум из распределения Гумбеля (формула 6 из статьи)
    noise = -logits.new_empty((samples, logits.numel())).exponential_(generator=generator).log()

    # добавляем шум к логитам
    noisy_logits = logits.detach() + noise

    # выбираем k - 1 наибольших значений и получаем их индексы
    indices = noisy_logits.topk(budget - 1, dim=-1).indices

    # создаем тензор всех возможных индексов логитов
    all_indices = torch.arange(logits.numel(), device=logits.device)

    # создаем маску выбранных индексов
    expanded_indices = indices.unsqueeze(-1)
    chosen = expanded_indices == all_indices
    chosen = chosen.to(torch.int64)

    # накапливаем информацию о выбранных индексах
    cumulative_chosen = chosen.cumsum(dim=1)
    # исключаем только ранее выбранные индексы
    excluded = cumulative_chosen - chosen
    # исключаем ранее выбранные индексы из дальнейшего выбора
    masked_logits = logits.masked_fill(excluded.bool(), -torch.inf)

    # вычисляем логарифм знаменателя (формула 5 из статьи)
    log_normalizers = torch.logsumexp(masked_logits, dim=-1)
    log_probabilities = (logits[indices] - log_normalizers).sum(dim=-1)

    # преобразуем выбранные индексы в расписания
    schedules = [compute_schedule(order) for order in indices]

    return schedules, log_probabilities


def reinforce_loss(errors, log_probabilities, entropy_weight):
    """
    Сравнивает расписания для одного промпта по MSE с учётом энтропии.
    Возвращает значение функции потерь для обновления логитов в REINFORCE.
    """

    # преобразуем список ошибок в тензор
    errors = log_probabilities.new_tensor(errors)

    # добавляем энтропийную регуляризацию (формула 3 из статьи)
    costs = errors + entropy_weight * log_probabilities.detach()
    mean_cost = costs.mean()
    advantages = costs - mean_cost

    # получаем кол-во сгенерированных расписаний
    n = len(costs)

    # вычисляем функцию потерь REINFORCE (формула 4 из статьи)
    loss = (advantages * log_probabilities).sum() / (n - 1)

    return loss


def train_policy(model, drawbench, rows, training):
    """
    Пробует разные расписания FORA и обновляет логиты шагов по MSE.
    Возвращает итоговое расписание и обученные логиты.
    """

    budget = training["budget"]
    updates = training["updates"]
    samples = training["samples_per_update"]
    learning_rate = training["learning_rate"]
    entropy_weight = training["entropy_weight"]
    initial_bias = training["initial_logit_bias"]

    generator = torch.Generator(device="cpu").manual_seed(training["seed"])

    logits = torch.zeros(model.num_steps - 1)
    # получаем индексы шагов из начального расписания
    initial_indices = [step - 1 for step in training["initial_compute_steps"] if step != 0]
    # увеличиваем начальные логиты шагов из лучшего расписания, 
    # который оказался лучше всех на прошлом экспе
    logits[initial_indices] = initial_bias

    logits.requires_grad_()
    optimizer = torch.optim.Adam([logits], lr=learning_rate)
    cache = FORA(model)
    progress = tqdm(range(updates), desc="Training ReCache")

    for update in progress:
        if update % len(rows) == 0:
            order = torch.randperm(len(rows), generator=generator).tolist()
        row = rows[order[update % len(rows)]]
        inputs = make_inputs(row, drawbench, model)

        schedules, log_probabilities = sample_schedules(
            logits, budget=budget, samples=samples, generator=generator
        )

        # создаем словарь для хранения ошибок уникальных расписаний
        errors_by_schedule = {}

        # создаем список ошибок для всех расписаний
        errors = []

        for schedule in schedules:
            key = tuple(schedule)
            if key not in errors_by_schedule:

                # генерируем изображение с текущим расписанием
                image, _ = model.generate(inputs, cache=cache, compute_steps=schedule)
                # получаем эталонное изображение для вычисления ошибки
                reference, _ = drawbench["references"][row[1]]

                diff = np.subtract(image, reference.numpy(), dtype=np.float32)

                # вычисляем и сохраняем pixel MSE
                errors_by_schedule[key] = np.mean((diff / 255) ** 2)

            errors.append(errors_by_schedule[key])

        # постепенно уменьшаем коэффициент энтропийной регуляризации
        weight = entropy_weight * (1 - update / updates)
        loss = reinforce_loss(errors, log_probabilities, entropy_weight=weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        progress.set_postfix(sample_mse=f"{sum(errors) / samples:.5f}")

    logits = logits.detach()
    # выбираем k - 1 наиболее важных шагов
    indices = logits.topk(budget - 1).indices
    schedule = compute_schedule(indices)

    return schedule, logits.tolist()


def build_variants(schedule, experiment):
    """
    Для каждого варианта берёт исходное расписание ReCache
    и добавляет или заменяет в нём один шаг.
    """

    variants = {}

    # добавляем один полный пересчёт
    for step in experiment.get("candidates", []):
        variants[f"add_{step}"] = sorted(schedule + [step])

    # каждую замену делаем в исходном расписании ReCache
    for old, new in experiment.get("swaps", []):
        steps = schedule.copy()
        steps.remove(old)
        variants[f"{old}_to_{new}"] = sorted(steps + [new])

    return variants
