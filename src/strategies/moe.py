import numpy as np
import torch


def get_embedding(embeds, mask):
    """
    Усредняет эмбеддинги токенов без паддинга и нормирует результат.
    Так у каждого промпта получается один вектор.
    """
    # усредняем только токены текста, без заполнения до длины 120
    tokens = embeds[mask.bool()]
    embedding = tokens.double().mean(dim=0).numpy()
    return embedding / np.linalg.norm(embedding)


def split_group(group, rng):
    """
    Ищет способ разделить промпты пополам так, чтобы похожие остались вместе.
    Возвращает направление, порог и маску правой группы.
    """
    middle = len(group) // 2
    best_score = (-1, -1)
    best_split = None

    # пробуем 12 начальных направлений, каждое уточняем до 24 раз
    for _ in range(12):
        direction = rng.standard_normal(group.shape[1])
        previous = None

        for _ in range(24):
            direction = direction / np.linalg.norm(direction)
            # скалярное произведение каждого вектора с выбранным направлением
            scores = np.einsum("nd,d->n", group, direction)

            # проводим границу между двумя центральными значениями
            ordered = np.sort(scores)
            low = ordered[middle - 1]
            high = ordered[middle]
            if high - low < 1e-12:
                break
            threshold = (low + high) / 2
            right = scores > threshold

            # чем ближе векторы друг к другу, тем длиннее их сумма
            left_sum = group[~right].sum(axis=0)
            right_sum = group[right].sum(axis=0)
            left_length = np.linalg.norm(left_sum)
            right_length = np.linalg.norm(right_sum)

            # при равном качестве выбираем более широкий зазор между группами
            score = (left_length + right_length, high - low)
            if score > best_score:
                best_score = score
                best_split = (direction, threshold, right)

            # если промпты перестали переходить между группами, деление уже не изменится
            if np.array_equal(right, previous):
                break
            previous = right
            # новое направление идёт от центра левой группы к центру правой
            direction = right_sum / right_length - left_sum / left_length

    if best_split is None:
        raise RuntimeError("Не удалось разделить группу по текстовым эмбеддингам")
    return best_split


def select_expert(embedding, router):
    """
    По эмбеддингу промпта находит номер эксперта в дереве.
    """
    group = 0
    for level in router:
        direction, threshold = level[group]
        if embedding @ direction.numpy() > threshold:
            group = 2 * group + 1
        else:
            group = 2 * group
    return group


def fit_router(rows, num_experts, seed):
    """
    Строит дерево для выбора эксперта. Возвращает само дерево
    и индексы промптов для обучения каждого эксперта.
    """
    embeddings = [get_embedding(embeds, mask) for _, _, (embeds, mask) in rows]
    # сортируем по самим векторам, чтобы дерево не зависело от порядка строк в датасете
    ordered = sorted(embeddings, key=lambda x: x.tobytes())
    groups = [np.stack(ordered)]
    rng = np.random.default_rng(seed)
    router = []

    # на каждом уровне число групп удваивается
    while len(groups) < num_experts:
        if 2 * len(groups) > num_experts:
            raise RuntimeError("Число экспертов должно быть степенью двойки")
        level = []
        new_groups = []
        for group in groups:
            direction, threshold, right = split_group(group, rng)
            level.append((torch.from_numpy(direction), float(threshold)))
            new_groups.append(group[~right])
            new_groups.append(group[right])
        router.append(level)
        groups = new_groups

    # для калибровки сохраняем исходный порядок промптов DrawBench
    indices = [[] for _ in range(num_experts)]
    for i, embedding in enumerate(embeddings):
        expert = select_expert(embedding, router)
        indices[expert].append(i)
    return router, indices


class MoE:
    """
    Выбирает одного эксперта по тексту промпта.
    У каждого эксперта свои корректоры, а сам PixArt у всех общий.
    """
    def __init__(self, model, router, experts):
        self.model = model
        self.latent_shape = model.latent_shape
        self.router = router
        self.experts = experts

    def generate(self, inputs, cache=None, compute_steps=None):
        mask = inputs["prompt_attention_mask"]
        embedding = get_embedding(inputs["prompt_embeds"], mask)
        index = select_expert(embedding, self.router)
        image, flops = self.model.generate(inputs, self.experts[index], compute_steps)

        # отдельно учитываем усреднение, нормировку и одно скалярное произведение на уровень
        width = len(embedding)
        router_flops = (int(mask.sum()) + 3) * width + len(self.router) * (2 * width - 1)
        return image, flops + router_flops
