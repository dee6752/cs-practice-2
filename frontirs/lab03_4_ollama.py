# Версия lab03_4.py для локального Ollama.
# Оригинал lab03_4.py не изменяется: он использует Responses API,
# которого у Ollama нет. Здесь те же задания выполнены через
# Chat Completions, а результаты пишутся в отдельную папку output_ollama.

import json
import os
import time
import zipfile
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output_ollama"
OUTPUT_DIR.mkdir(exist_ok=True)

load_dotenv(BASE_DIR / ".env.ollama")

api_key = os.getenv("LLM_API_KEY", "ollama")
base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
model_name = os.getenv("LLM_MODEL", "qwen2.5:3b")

client = OpenAI(
    api_key=api_key,
    base_url=base_url,
    timeout=120.0,
)

# Ответы на вопросы:
# 1. .env хранит настройки и секреты отдельно от исходного кода.
# 2. LLM_BASE_URL — адрес API-сервера, LLM_MODEL — имя модели.
# 3. API-ключ секретный: его нельзя передавать другим людям
#    или прикладывать к сдаче, чтобы им не воспользовались.


def ask(question, system="Отвечай кратко по-русски. Не используй другие языки."):
    started_at = time.perf_counter()

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
        temperature=0.3,
    )

    elapsed_seconds = time.perf_counter() - started_at
    answer = response.choices[0].message.content or ""

    return response, answer, elapsed_seconds


response, answer, _ = ask(
    "Что такое словарь в Python?",
    system=(
        "Отвечай по-русски ровно одним коротким предложением. "
        "Не используй другие языки."
    ),
)

print("Ответ на первый вопрос:", answer)

(OUTPUT_DIR / "first_answer.txt").write_text(
    answer,
    encoding="utf-8",
)

# Ответы на вопросы:
# 1. instructions задаёт правила и стиль ответа модели.
# 2. input передаёт вопрос или основное сообщение модели.
# 3. Запрос отправляет метод client.chat.completions.create().
# 4. Готовый текст находится в поле choices[0].message.content.


questions = [
    "Что такое ключ словаря?",
    "Что такое значение словаря?",
    "Как получить значение по ключу?",
]

times = []
timing_data = []
token_response = None

for index, question in enumerate(questions):
    measured_response, measured_answer, elapsed_seconds = ask(question)

    times.append(elapsed_seconds)

    timing_data.append({
        "question": question,
        "time_seconds": elapsed_seconds,
    })

    print(f"\nВопрос: {question}")
    print(f"Время: {elapsed_seconds:.4f} секунд")
    print(f"Ответ: {measured_answer}")

    if index == 0:
        token_response = measured_response

average_seconds = sum(times) / len(times)

timing_report = {
    "measurements": timing_data,
    "average_seconds": average_seconds,
}

(OUTPUT_DIR / "timing_report.json").write_text(
    json.dumps(timing_report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\nСреднее время:", round(average_seconds, 4), "секунд")

print("\nID ответа:", token_response.id)
print("Статус:", token_response.choices[0].finish_reason)

usage = token_response.usage

if usage is None:
    print("Сервер не вернул сведения о токенах")
else:
    print("Входные токены:", usage.prompt_tokens)
    print("Выходные токены:", usage.completion_tokens)
    print("Всего токенов:", usage.total_tokens)

# Ответы на вопросы:
# 1. perf_counter() измеряет время от начала вызова API
#    до получения ответа.
# 2. Три времени записаны в timing_report.json.
#    Среднее вычислено как сумма времён, делённая на 3.
# 3. Токены находятся в response.usage:
#    prompt_tokens, completion_tokens и total_tokens.
# 4. finish_reason показывает, как завершилась генерация.
# 5. Трёх запусков мало для надёжного вывода:
#    на время влияют нагрузка и случайные колебания.


class MovieTicket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    movie: Literal["space", "ocean", "forest"] | None
    ticket_count: int | None = Field(ge=1, le=6)
    session: Literal["morning", "day", "evening"] | None
    format: Literal["2d", "3d"] | None

    is_ready: bool
    clarification_question: str | None


messages = [
    "Два билета на фильм space на вечерний сеанс в 3D",
    "Один билет на ocean на утренний сеанс в 2D",
    "Хочу билет на фильм forest",
]

entities_data = []

for message in messages:
    try:
        structured_response = client.beta.chat.completions.parse(
            model=model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Извлеки данные билета на фильм из сообщения. "
                        "Не добавляй поля вне схемы. Если сведения не указаны "
                        "в сообщении, ставь null. Не подставляй значения по "
                        "умолчанию и не угадывай. Пример: «Хочу билет на фильм "
                        "forest» — известен только фильм, поэтому "
                        "ticket_count=null, session=null, format=null, "
                        "is_ready=false, а clarification_question содержит "
                        "один вопрос. Если все данные есть, is_ready=true, "
                        "а clarification_question=null."
                    ),
                },
                {"role": "user", "content": message},
            ],
            response_format=MovieTicket,
            temperature=0.1,
        )

        result = structured_response.choices[0].message.parsed

        if result is None:
            print("\nСтруктурированный объект не получен.")
            print("Причина:", structured_response.choices[0].finish_reason)
            print("Содержимое:", structured_response.choices[0].message.content)
            continue

        if result.is_ready and result.clarification_question:
            result = result.model_copy(
                update={"clarification_question": None}
            )

        if not result.is_ready:
            question = (result.clarification_question or "").strip()

            if question.lower() in {"", "null", "none"}:
                result = result.model_copy(
                    update={
                        "clarification_question": "Уточните недостающие данные."
                    }
                )

        print("\nРаспознанный билет:")
        print(result)

        entities_data.append(result.model_dump(mode="json"))

    except Exception as error:
        print("\nОшибка структурированного ответа:")
        print(type(error).__name__, error)

(OUTPUT_DIR / "entities_data.json").write_text(
    json.dumps(entities_data, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

# Ответы на вопросы:
# 1. movie, ticket_count, session и format описывают билет.
#    Literal ограничивает допустимые варианты, Field задаёт
#    диапазон количества билетов от 1 до 6.
#    None допускает отсутствие неизвестных данных.
# 2. is_ready=True означает, что данных достаточно;
#    False означает, что требуется уточнение.
# 3. extra="forbid" запрещает модели добавлять поля,
#    которых нет в нашей схеме.
# 4. response_format=MovieTicket задаёт Pydantic-модель
#    для структуры ответа.
# 5. parsed содержит объект по заданной схеме,
#    а content содержит обычный текст ответа.


dialogue = [
    {
        "role": "system",
        "content": "Отвечай кратко на русском языке. Не используй другие языки.",
    },
    {
        "role": "user",
        "content": "Что такое ключ словаря?",
    },
]

first = client.chat.completions.create(
    model=model_name,
    messages=dialogue,
    temperature=0.3,
)

first_answer = first.choices[0].message.content or ""

dialogue.append(
    {"role": "assistant", "content": first_answer}
)
dialogue.append(
    {"role": "user", "content": "Покажи один короткий пример словаря."}
)

second = client.chat.completions.create(
    model=model_name,
    messages=dialogue,
    temperature=0.3,
)

second_answer = second.choices[0].message.content or ""

print("\nПервый ответ:", first_answer)
print("Второй ответ:", second_answer)

(OUTPUT_DIR / "dialogue_answer.txt").write_text(
    second_answer,
    encoding="utf-8",
)

# Ответы на вопросы:
# 1. История сообщений связывает второй запрос с первым
#    и позволяет модели продолжить диалог с его контекстом.
# 2. Системное сообщение задаёт правила ответа.
# 3. Второй запрос тоже обрабатывается моделью и расходует
#    токены на новый ввод и генерацию ответа.


zip_path = BASE_DIR / "output_ollama.zip"

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
    for file_path in OUTPUT_DIR.iterdir():
        if file_path.is_file():
            archive.write(file_path, arcname=file_path.name)

print("\nГотово! Результаты сохранены в папке output_ollama.")
print("Архив создан:", zip_path.name)
