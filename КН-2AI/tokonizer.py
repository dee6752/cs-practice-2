"""Токенизатор для датасета кода.

Используется BPE-токенизатор CodeSearchNet, обученный на большом корпусе
Python-кода: он разбивает код на осмысленные куски лучше, чем байты.
"""
from transformers import AutoTokenizer

CONTEXT_LENGTH = 128
TOKENIZER_NAME = "huggingface-course/code-search-net-tokenizer"

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)


def tokenize(element):
    """Превращает примеры датасета в последовательности по CONTEXT_LENGTH токенов.

    Длинный файл разрезается на несколько кусков (overflowing tokens),
    последний неполный кусок отбрасывается, чтобы все последовательности
    были одной длины 128.
    """
    outputs = tokenizer(
        element["content"],
        truncation=True,
        max_length=CONTEXT_LENGTH,
        return_overflowing_tokens=True,
        return_length=True,
    )
    input_batch = []
    for length, input_ids in zip(outputs["length"], outputs["input_ids"]):
        if length == CONTEXT_LENGTH:
            input_batch.append(input_ids)
    return {"input_ids": input_batch}
