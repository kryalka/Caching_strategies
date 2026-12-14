import torch
import torch.nn.functional as F
from diffusers.models.modeling_outputs import Transformer2DModelOutput


GUIDANCE_SCALE = 4.5


def conditional_inputs(inputs):
    """
    Оставляет вторую строку батча с исходным промптом.
    Первая строка с пустым промптом здесь не нужна.
    """
    single = inputs.copy()
    for key in ("encoder_hidden_states", "encoder_attention_mask", "attention_mask", "timestep"):
        if inputs.get(key) is not None:
            # оставляем только условную ветвь
            single[key] = inputs[key][1:]

    if inputs.get("added_cond_kwargs") is not None:
        single["added_cond_kwargs"] = {}
        for key, value in inputs["added_cond_kwargs"].items():
            single["added_cond_kwargs"][key] = value[1:] if value is not None else None
    return single


def cfg_features(sample, output, anchor):
    """
    Собирает 25 признаков для корректора CFG.
    Также возвращает предсказание шума с промптом и прошлую поправку.
    """
    last_sample, last_output, previous_output = anchor
    channels = sample.shape[1]
    sample = sample.float()
    cond = output[:, :channels].float()

    # на шаге 7 используем два предыдущих полных пересчёта — 6 и 5
    # на шаге 16 — 12 и 9
    last_uncond, last_cond = last_output[:, :channels].float().chunk(2)
    prev_uncond, prev_cond = previous_output[:, :channels].float().chunk(2)

    # g - то, что прибавляем к условному предсказанию, чтобы получить CFG
    g = (GUIDANCE_SCALE - 1) * (last_cond - last_uncond)
    prev_g = (GUIDANCE_SCALE - 1) * (prev_cond - prev_uncond)

    # шесть групп по четыре канала и единица для смещения
    cond_diff = cond - last_cond
    sample_diff = sample - last_sample.float()
    g_diff = g - prev_g
    # единицы для смещения в линейной регрессии
    ones = torch.ones_like(cond[:, :1])

    # объединяем все 25 признаков
    features = torch.cat([sample, cond, cond_diff, sample_diff, g, g_diff, ones], dim=1)
    return features, cond, g


def predict_cfg(sample, output, anchor, weights, return_dict):
    """
    Восстанавливает предсказание шума для пустого промпта
    и возвращает обе ветви в том порядке, в котором их ждёт PixArt.
    """
    features, cond, g = cfg_features(sample, output, anchor)

    # свёртка 1 на 1 применяет одну и ту же регрессию в каждой точке латента
    delta = F.conv2d(features, weights[:, :, None, None])

    # меняем только каналы шума, остальные каналы оставляем как у условной ветви
    uncond = output.clone()
    uncond[:, :sample.shape[1]] = cond - (g + delta) / (GUIDANCE_SCALE - 1)
    combined = torch.cat([uncond, output])

    if return_dict:
        return Transformer2DModelOutput(sample=combined)
    return (combined,)
