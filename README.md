Задача: сохраняем исходное расписание из 25 шагов, промпты и начальный шум. При генерации нельзя обращаться к эталонным изображениям. Бюджет на денойзинг — в среднем **не более 120 TFLOPs на изображение**.

## Основные эксперименты

Локальная MSE рассчитана на всех 200 промптах DrawBench. Для калибровки MoE-16 использованы те же 200 промптов, по 12–13 на эксперта.

| Метод | Промптов для калибровки | MSE ↓ | Kaggle Public ↓ | TFLOPs/изобр. |
|:---|---:|---:|---:|---:|
| FORA, равномерное расписание | — | 0.026973 | 0.028220 | 117.23 |
| FORA с корректорами | 24 | 0.013791 | 0.015338 | 117.23 |
| FORA с корректорами и скрытыми представлениями | 24 | 0.013080 | 0.014482 | 117.24 |
| L²P | 24 | 0.012973 | 0.014301 | 117.17 |
| FORA -> L²P | 24 | 0.012610 | 0.013952 | 117.19 |
| FORA -> L²P + Single CFG | 24 | 0.012418 | 0.013788 | 117.18 |
| **FORA -> L²P + Single CFG + MoE-16** | **200** | **0.010522** | **0.011211** | **117.18** |

Гибрид использует FORA до шага 9 и L²P после него. На шагах 7 и 16 Single CFG вычисляет только условную ветвь. MoE выбирает по тексту промпта один из 16 наборов корректоров. [Подробности экспериментов](dosc/report.pdf).

## Запуск

Для запуска MoE-16 положите `teacher.pt` из задания в корень репозитория. Выполните команды из этой папки в окружении с Python 3.12 и GPU с CUDA.

```bash
python -m pip install torch torchvision diffusers transformers accelerate sentencepiece safetensors numpy matplotlib tqdm pyyaml
python -m src.run_moe calibrate
python -m src.run_moe submission
```

Скрипты сохраняют метрики и CSV в `src/runs/`. В [ноутбуке](task_kaggle_colab.ipynb) можно запустить MoE-16, гибрид с Single CFG и без него, а также три расписания FORA через **Run All**.

<details>
<summary>Как запустить остальные методы из терминала</summary>

```bash
python baseline.py
python -m src.run_fora_residual fora_improved.yaml
python -m src.run_l2p
python -m src.run_hybrid hybrid.yaml
python -m src.run_hybrid single_cfg.yaml
```

Для оценки на всех 200 промптах после калибровки задайте `mode: submission` в соответствующих файлах [configs/](configs/) и повторите команды `python -m`. Для FORA в `fora_improved.yaml` используйте `strength: 0` без скрытых представлений и `strength: 0.6` с ними.

</details>

## Лучший результат

MoE-16 снизил MSE на **61%** относительно равномерного FORA и потребовал на **64%** меньше вычислений, чем полный инференс.

![Красный автомобиль. Слева направо — эталон PixArt-α, полный инференс и лучшее решение MoE-16 при 117.18 TFLOPs.](dosc/best-solution.png)
