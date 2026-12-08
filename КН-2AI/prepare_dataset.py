"""Подготовка датасета CodeParrot-DS для обучения своей модели.

Шаги:
  1. скачать data-science подмножество CodeParrot (train + valid) с HF;
  2. нарезать код на последовательности по 128 токенов;
  3. сохранить готовый токенизированный датасет на диск (arrow), чтобы
     не повторять это при каждом запуске обучения.

Кэш HF перенаправлен на D:, потому что на C: мало места:
    D:\\hf\\hub      - скачанные файлы датасета
    D:\\hf\\datasets - кэш библиотеки datasets

Запуск (из папки КН-2AI, в активированном venv):
    python prepare_dataset.py
"""
import os

# важно: задать ДО импорта datasets/transformers
os.environ.setdefault(
    "HF_HOME",
    r"D:\HONOR Share\игры\cs-practice-2-main\frontirs\Python_script\hf_cache",
)

import time

from datasets import load_dataset

from tokonizer import CONTEXT_LENGTH, tokenize

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenized_ds")

SPLITS = [
    ("train", "train"),
    ("valid", "validation"),
]


def prepare(split: str, hf_split: str) -> None:
    print(f"[{split}] HF_HOME={os.environ.get('HF_HOME')}", flush=True)
    print(f"[{split}] загрузка huggingface-course/codeparrot-ds-{split} ...", flush=True)
    ds = load_dataset(f"huggingface-course/codeparrot-ds-{split}", split=hf_split)
    print(f"[{split}] файлов кода: {len(ds):,}", flush=True)

    tok = ds.map(
        tokenize,
        batched=True,
        remove_columns=ds.column_names,
        desc=f"tokenize {split}",
    )
    print(f"[{split}] последовательностей по {CONTEXT_LENGTH}: {len(tok):,}", flush=True)

    path = os.path.join(OUT_DIR, split)
    tok.save_to_disk(path)
    print(f"[{split}] сохранено в {path}", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    for split, hf_split in SPLITS:
        prepare(split, hf_split)
    print(f"готово за {(time.time() - t0) / 60:.1f} мин", flush=True)
