from copy import copy

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from tqdm.auto import tqdm

from .data import make_inputs
from .strategies.fora_hidden import FORAHidden, to_patches
from .strategies.fora_residual import FORAResidual, residual_features
from .strategies.l2p import L2P
from .strategies.single_cfg import GUIDANCE_SCALE, cfg_features, conditional_inputs


@torch.inference_mode()
def calibrate_fora(model, drawbench, config):
    """
    Обучает корректоры FORA по очереди.
    Например, при обучении на шаге 4 уже учитывает поправку с шага 1.
    Для каждого шага возвращает ядро свёртки и смещение.
    """
    calibration = config["calibration"]
    rows = [drawbench["rows"][i] for i in calibration["prompt_indices"]]
    next_steps = config["next_latent_steps"]
    steps = sorted(config["epsilon_steps"] + next_steps)
    generator = torch.Generator().manual_seed(calibration["seed"])
    weights = {}

    with sdpa_kernel(SDPBackend.MATH):
        # латенты учителя нужны только для шагов с целью next_latent
        teacher = {}
        # запускаем полный PixArt без кеширования до последнего необходимого шага 
        # и запоминаем нужные промежуточные латенты
        if next_steps:
            teacher = collect_teacher_next_latents(model, drawbench, rows, next_steps)
        # последовательно!!! обучаем корректоры
        for step in steps:
            # в исходном эксперименте после шагов 1, 4 и 7 начинался новый запуск
            if step == calibration["reset_seed_at"]:
                generator.manual_seed(calibration["seed"])

            # при обучении следующего корректора уже применяем предыдущие
            cache = FORAResidual(model, weights, config["compute_steps"])
            # создаём FORA со всеми уже обученными корректорами
            weights[step] = fit_step(model, drawbench, rows, cache, step, calibration, generator, teacher)

    return weights


@torch.inference_mode()
def calibrate_hidden(model, drawbench, config, weights):
    """
    Обучает второй корректор на ошибках, которые остались после первого.
    Для этого берёт скрытые представления из последнего блока PixArt.
    """
    # на вход уже передаются weights, которые мы получили из первой функции
    calibration = config["calibration"].copy()
    calibration["ridge"] = config["hidden"]["ridge"]
    # для первых корректоров — 0.001
    # для дополнительных — 0.03
    rows = [drawbench["rows"][i] for i in calibration["prompt_indices"]]
    heads = {}

    with sdpa_kernel(SDPBackend.MATH):
        for step in config["hidden"]["steps"]:
            # при обучении используем одни и те же позиции на всех шагах
            generator = torch.Generator().manual_seed(calibration["seed"])

            # предыдущие дополнительные поправки включены с полной силой
            cache = FORAHidden(model, weights, config["compute_steps"], heads, strength=1.0)
            heads[step] = fit_step(model, drawbench, rows, cache, step, calibration,
                                   generator, teacher={}, hidden=True)
    return heads


def prepare_prompt(model, drawbench, row):
    """
    Готовит начальный шум и данные для двух ветвей CFG.
    В первой строке батча пустой промпт, во второй — исходный.
    """
    inputs = make_inputs(row, drawbench, model)
    scheduler = model.pipe.scheduler

    # сохраняем расписание из 25 шагов, даже если остановимся раньше
    scheduler.set_timesteps(model.num_steps, device=model.device)
    scheduler.set_begin_index(0)
    sample = inputs["latents"].to(model.device) * scheduler.init_noise_sigma

    # сначала пустой промпт, затем исходный
    # например для нашего первого промпта
    # embeds[0] — эмбеддинг пустого промпта
    # embeds[1] — эмбеддинг «A red colored car.»
    embeds = torch.cat([inputs["negative_prompt_embeds"], inputs["prompt_embeds"]])
    mask = torch.cat([inputs["negative_prompt_attention_mask"], inputs["prompt_attention_mask"]])
    embeds = embeds.to(model.device, model.pipe.transformer.dtype)

    # передаём в PixArt размер изображения и
    # соотношение сторон для обеих ветвей
    height, width = sample.shape[-2:]
    scale = model.pipe.vae_scale_factor
    resolution = [height * scale, width * scale]
    conditions = {
        "encoder_hidden_states": embeds, # текстовые эмбеддинги, полученные с помощью T5
        "encoder_attention_mask": mask.to(model.device), # маска внимания
        "added_cond_kwargs": {
            "resolution": embeds.new_tensor([resolution, resolution]), # разрешение изображения
            "aspect_ratio": embeds.new_tensor([[height / width], [height / width]]) # соотношение сторон
        }
    }
    return sample, conditions


def predict_noise(model, sample, timestep, conditions):
    """
    Объединяет предсказания с промптом и без него по формуле CFG.
    Возвращает предсказанный шум на текущем шаге.
    """
    latents = torch.cat([sample, sample])
    latents = model.pipe.scheduler.scale_model_input(latents, timestep)
    output = model.pipe.transformer(
        latents, timestep=timestep.expand(2), **conditions, return_dict=False
    )[0]

    # стандартный guidance_scale в нашем PixArt
    unconditional, conditional = output.chunk(2)
    prediction = unconditional + GUIDANCE_SCALE * (conditional - unconditional)

    # оставляем каналы шума, отбрасываем предсказанную дисперсию
    return prediction[:, :sample.shape[1]]


def collect_teacher_next_latents(model, drawbench, rows, steps):
    """
    Запускает PixArt без кеша и запоминает латенты после выбранных шагов.
    """
    teacher = {step: [] for step in steps}
    scheduler = model.pipe.scheduler
    last_step = max(steps)

    for row in tqdm(rows, desc="Получаем латенты учителя"):
        sample, conditions = prepare_prompt(model, drawbench, row)
        for step, timestep in enumerate(scheduler.timesteps[:last_step + 1]):
            prediction = predict_noise(model, sample, timestep, conditions)
            sample = scheduler.step(prediction, timestep, sample).prev_sample

            if step in teacher:
                teacher[step].append(sample.float().cpu())

    return teacher


def replay_step(scheduler, prediction, sample):
    """
    На копии солвера проверяет, какой латент получится после одного шага.
    """
    solver = copy(scheduler)
    solver.model_outputs = []
    for output in scheduler.model_outputs:
        if output is not None:
            output = output.to(prediction.dtype)
        solver.model_outputs.append(output)

    timestep = solver.timesteps[solver.step_index]
    return type(solver).step(solver, prediction, timestep, sample).prev_sample


def collect_next_latent_residual(scheduler, prediction, sample, teacher_next):
    """
    Считает, сколько добавить к предсказанному шуму, чтобы следующий
    латент стал ближе к латенту учителя.
    """
    next_sample = replay_step(scheduler, prediction, sample)
    error = teacher_next.to(sample.device) - next_sample.float()

    # измеряем, как меняется следующий латент при добавлении единицы к шуму
    current = replay_step(scheduler, prediction.float(), sample.float())
    shifted = replay_step(scheduler, prediction.float() + 1, sample.float())
    gain = (shifted - current).mean().item()
    return error / gain


def collect_residual(model, drawbench, row, cache, target_step, teacher_next, hidden=False):
    """
    Собирает один пример для обучения корректора FORA.
    Возвращает признаки и поправку к шуму для выбранного шага.
    """
    sample, conditions = prepare_prompt(model, drawbench, row)
    scheduler = model.pipe.scheduler

    # доходим до нужного шага с уже обученными корректорами
    # включаем кеширование FORA и уже обученные корректоры
    with cache.inference():
        for step, timestep in enumerate(scheduler.timesteps):
            # получаем предсказание шума
            prediction = predict_noise(model, sample, timestep, conditions)
            if step == target_step:
                if hidden:
                    # базовая поправка тут уже должна бытьь учтена
                    prediction = cache.correct_prediction(step, prediction, sample, cache.anchor)
                    features = cache.features()
                else:
                    features = residual_features(prediction, sample, cache.anchor)
                break
            # дошли ли мы до шага, для которого обучаем корректор
            # если ещё не дошли, переходим к следующему латенту
            sample = scheduler.step(prediction, timestep, sample).prev_sample

    if teacher_next is None:
        # пересчитываем шум без кеша на том же самом латенте FORA
        exact = predict_noise(model, sample, timestep, conditions)
        target = exact.float() - prediction.float()
    else:
        # хотим попасть в следующий латент учителя
        target = collect_next_latent_residual(scheduler, prediction, sample, teacher_next)

    return features, target


def fit_step(model, drawbench, rows, cache, step, calibration, generator, teacher, hidden=False):
    """
    Обучает корректор FORA для одного шага.
    Для основной поправки возвращает ядро свёртки 3×3 и смещение,
    для дополнительной — матрицу весов.
    """
    channels = model.latent_shape[1]
    for i, row in enumerate(tqdm(rows, desc="Калибруем шаг " + str(step))):
        teacher_next = None
        if step in teacher:
            teacher_next = teacher[step][i]
        features, target = collect_residual(model, drawbench, row, cache, step, teacher_next, hidden)

        if hidden:
            # строка соответствует одному токену и участку шума 2 на 2
            patches = features
            targets = to_patches(target)
        else:
            # строка соответствует окну 3 на 3 и его центральной позиции
            patches = F.unfold(features, kernel_size=3, padding=1)[0].T
            targets = target.flatten(2)[0].T

        # число признаков и ответов в двух вариантах разное
        if i == 0:
            size = patches.shape[1] + 1
            xtx = torch.zeros(size, size, dtype=torch.float64)
            xty = torch.zeros(size, targets.shape[1], dtype=torch.float64)

        positions = torch.randperm(len(patches), generator=generator)
        positions = positions[:calibration["samples_per_prompt"]].to(model.device)
        x = patches[positions].cpu().double()
        y = targets[positions].cpu().double()

        # последний столбец нужен для обучения смещения
        x = torch.cat([x, torch.ones_like(x[:, :1])], dim=1)

        # накапливаем X^T X и X^T Y, чтобы не хранить все примеры в памяти
        xtx.addmm_(x.T, x)
        xty.addmm_(x.T, y)

    # регуляризуем веса пропорционально масштабу признаков
    # смещение не трогаем
    diagonal = xtx.diagonal()[:-1]
    penalty = calibration["ridge"] * diagonal
    num_samples = xtx[-1, -1]
    min_penalty = num_samples * torch.finfo(xtx.dtype).eps
    diagonal += penalty.clamp_min(min_penalty)

    solution = torch.linalg.solve(xtx, xty)
    if hidden:
        return solution.float().contiguous()

    # только для обычного корректора нужны ядро 3 на 3 и смещение
    kernel = solution[:-1].T.reshape(channels, 4 * channels, 3, 3)
    bias = solution[-1]
    return kernel.float(), bias.float()


def collect_l2p_pair(model, drawbench, row, cache, compute_steps, t, teacher_next):
    """
    Собирает один пример для обучения L²P.
    X_t содержит предсказания шума после CFG на прошлых полных шагах,
    а Y_t — шум, который нужно предсказать на шаге t.
    """
    sample, conditions = prepare_prompt(model, drawbench, row)
    scheduler = model.pipe.scheduler
    history = []

    # до шага t уже применяем все ранее обученные строки W
    with cache.inference(compute_steps):
        for j, timestep in enumerate(scheduler.timesteps):
            prediction = predict_noise(model, sample, timestep, conditions)
            if j == t:
                break
            if j in compute_steps:
                history.append(prediction)
            sample = scheduler.step(prediction, timestep, sample).prev_sample

    # для регрессии берём шум после CFG 
    # при генерации всё те же веса применяются к выходам обеих ветвей PixArt до CFG
    X_t = torch.stack(history).flatten(1)
    correction = collect_next_latent_residual(scheduler, prediction, sample, teacher_next)
    Y_t = prediction.float() + correction
    return X_t.cpu().double(), Y_t.flatten().cpu().double()


def fit_l2p_step(XX, XY, ridge):
    """
    Подбирает веса для одного шага L²P. От них зависит вклад
    каждого прошлого пересчёта в прогноз.
    """
    # регуляризация в сторону повторения последнего полного выхода
    # например для нашего случая:
    # шаг 4: предпочтительные веса равны [0, 0, 1]
    penalty = ridge * XX.diagonal().mean()
    penalty = penalty.clamp_min(torch.finfo(XX.dtype).eps)
    XX.diagonal().add_(penalty)
    XY[-1] += penalty
    return torch.linalg.solve(XX, XY).float()


@torch.inference_mode()
def calibrate_l2p(model, drawbench, config):
    """
    Заполняет матрицу весов L²P по одной строке на каждый пропущенный шаг.
    При обучении следующей строки использует уже найденные веса.
    """
    calibration = config["calibration"]
    rows = [drawbench["rows"][i] for i in calibration["prompt_indices"]]
    compute_steps = config["compute_steps"]
    skipped = [t for t in range(model.num_steps) if t not in compute_steps]

    with sdpa_kernel(SDPBackend.MATH):
        teacher = collect_teacher_next_latents(model, drawbench, rows, skipped)

    W = torch.zeros(model.num_steps, model.num_steps, device=model.device, dtype=torch.float32)
    # у каждого промпта свой кеш
    # и он нужен только во время калибровки
    full_outputs = [{} for _ in rows]

    for t in skipped:
        # k — сколько полных пересчётов было до шага t
        k = sum(j < t for j in compute_steps)
        # пока веса шага t не обучены, повторяем последний полный выход
        W[t, k - 1] = 1

        # копим X_t @ X_t.T и X_t @ Y_t по всем промптам
        XX = torch.zeros(k, k, dtype=torch.float64)
        XY = torch.zeros(k, dtype=torch.float64)
        for i, row in enumerate(tqdm(rows, desc="Калибруем L²P на шаге " + str(t))):
            cache = L2P(model, W, full_outputs[i])
            X_t, Y_t = collect_l2p_pair(model, drawbench, row, cache, compute_steps, t, teacher[t][i])
            XX.addmm_(X_t, X_t.T)
            XY.addmv_(X_t, Y_t)

        W[t, :k] = fit_l2p_step(XX, XY, calibration["ridge"])

    return W.cpu()


def collect_cfg_pair(model, drawbench, row, cache, step):
    """
    Возвращает признаки и ошибку, которая получится, если к предсказанию
    с промптом прибавить прошлую поправку CFG.
    """
    sample, conditions = prepare_prompt(model, drawbench, row)
    scheduler = model.pipe.scheduler

    # до нужного шага юзаем гибрид из предыдущего эксперимента
    with cache.inference():
        for timestep in scheduler.timesteps[:step]:
            prediction = predict_noise(model, sample, timestep, conditions)
            sample = scheduler.step(prediction, timestep, sample).prev_sample
        anchor = cache.cfg_anchor

    # отдельно запускаем условную ветвь
    timestep = scheduler.timesteps[step]
    latent = scheduler.scale_model_input(sample, timestep)
    output = model.pipe.transformer(
        latent, timestep=timestep.expand(1), **conditional_inputs(conditions), return_dict=False
    )[0]
    features, cond, g = cfg_features(latent, output, anchor)

    # учимся исправлять разницу между точным CFG и оценкой по прошлой поправке
    exact = predict_noise(model, sample, timestep, conditions)
    target = exact.float() - (cond + g)
    return features, target


def fit_cfg_step(XX, XY, ridge):
    """
    Подбирает веса и смещение, чтобы предсказать, как изменится
    поправка CFG на этом шаге.
    """
    # последний признак всегда равен единице, поэтому здесь число примеров и их суммы
    count = XX[-1, -1]
    mean_x = XX[:-1, -1] / count
    mean_y = XY[-1] / count

    # центрируем признаки и поправки
    cov_x = XX[:-1, :-1] / count - torch.outer(mean_x, mean_x)
    cov_xy = XY[:-1] / count - torch.outer(mean_x, mean_y)

    # учитываем масштаб каждого признака и отдельно восстанавливаем смещение
    penalty = ridge * cov_x.diagonal().clamp_min(1e-10)
    weights = torch.linalg.solve(cov_x + penalty.diag(), cov_xy)
    bias = mean_y - mean_x @ weights
    return torch.cat([weights.T, bias[:, None]], dim=1).float()


@torch.inference_mode()
def calibrate_cfg(model, drawbench, cache, prompt_indices, ridge):
    """
    Обучает отдельный корректор CFG для каждого из шагов 16 и 7.
    Каждый корректор по 25 признакам предсказывает поправку для 4 каналов шума.
    """
    weights = {}
    with sdpa_kernel(SDPBackend.MATH):
        # в обоих вариантах эксперимента используем одни и те же веса шага 16
        for step in (16, 7):
            XX = torch.zeros(25, 25, dtype=torch.float64)
            XY = torch.zeros(25, 4, dtype=torch.float64)

            for i in tqdm(prompt_indices, desc="Калибруем CFG на шаге " + str(step)):
                row = drawbench["rows"][i]
                features, target = collect_cfg_pair(model, drawbench, row, cache, step)
                x = features[0].flatten(1).cpu().double()
                y = target[0].flatten(1).cpu().double()
                XX.addmm_(x, x.T)
                XY.addmm_(x, y.T)

            weights[step] = fit_cfg_step(XX, XY, ridge)
    return weights
