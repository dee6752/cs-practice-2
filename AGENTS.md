# Правила проекта

## Автор

Трут Николай Иванович, группа КН-2.

## Структура

- `supermarket_project/` — основной проект по анализу продаж супермаркета.
- `frontirs/` — лабораторные работы по AI.
- `supermarket_project/data/source.csv` — исходные данные.
- `supermarket_project/results/answers.txt` — результаты расчётов.
- `supermarket_project/report.md` — отчёт с выводами.
- `supermarket_project/dashboard/` — ссылка и скриншот DataLens.

## Правила

- Не коммитить `frontirs/.env` и другие файлы с ключами.
- Для запуска Python использовать `.venv-1\Scripts\python.exe`.
- Не менять формат `source.csv` и не пересохранять его в Excel.
- Сравнение городов должно включать все три города.
- Не обходить сетевые ограничения вуза.

## Локальный AI

Ollama работает на `http://localhost:11434/v1`.

Модели:

- `qwen2.5:3b` — чат;
- `qwen2.5-coder:3b` — код;
- `bge-m3` — эмбеддинги.

Подробности: `frontirs/OLLAMA.md`.
